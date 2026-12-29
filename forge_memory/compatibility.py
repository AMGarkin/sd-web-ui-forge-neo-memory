"""Compatibility checks for the private Forge Neo functions the extension wraps."""

import ast
from copy import deepcopy
from hashlib import sha256


def _definition(scope, name):
    """Resolve a dotted AST definition name, raising LookupError if it is missing or ambiguous."""
    for part in name.split("."):
        matches = [
            node for node in scope.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == part
        ]
        if len(matches) != 1:
            raise LookupError(name)
        scope, = matches
    return scope


def _syntax(value):
    """Normalize AST nodes to tuples without source locations, docstrings, or empty fields."""
    if isinstance(value, ast.AST):
        fields = []
        for key, child in ast.iter_fields(value):
            if key == "body" and isinstance(value, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if ast.get_docstring(value, clean=False) is not None:
                    child = child[1:]
            # Python versions can add empty optional AST fields.
            if child is not None and child != []:
                fields.append((key, _syntax(child)))
        return type(value).__name__, tuple(fields)
    if isinstance(value, list):
        return tuple(_syntax(item) for item in value)
    return value


def _read_only_guard(node):
    """Allow extra Hires conditions made of option reads and boolean comparisons."""
    for part in ast.walk(node):
        if isinstance(part, ast.Call):
            if not (isinstance(part.func, ast.Name) and part.func.id == "getattr"
                    and len(part.args) == 3 and not part.keywords
                    and isinstance(part.args[0], ast.Name) and part.args[0].id == "p"
                    and isinstance(part.args[1], ast.Constant) and isinstance(part.args[1].value, str)
                    and isinstance(part.args[2], ast.Constant)):
                return False
        elif isinstance(part, ast.Name):
            if part.id not in {"p", "args", "opts", "getattr"}:
                return False
        elif not isinstance(part, (ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Compare,
                                   ast.Is, ast.IsNot, ast.Eq, ast.NotEq, ast.Attribute, ast.Load, ast.Constant)):
            return False
    return True


PROCESSING = "process_images StableDiffusionProcessing.cached_params"
RELOAD = "forge_model_reload"
UNLOAD = "SdModelData unload_model_weights"
_UPSCALE = _syntax(ast.parse("getattr(p, 'txt2img_upscale', False)", mode="eval").body)
_CLEANUP = _syntax(ast.parse("gc.collect()\nmemory_management.soft_empty_cache()").body)
_TIMER_RECORD = _syntax(ast.parse("timer.record", mode="eval").body)


class _Structure(ast.NodeTransformer):
    """Remove only reviewed variations. Keep defaults, decorators and executable operations."""

    def visit_FunctionDef(self, node):
        if node.returns and not any(isinstance(part, ast.Call) for part in ast.walk(node.returns)):
            node.returns = None
        return self.generic_visit(node)

    def visit_arg(self, node):
        if node.annotation and not any(isinstance(part, ast.Call) for part in ast.walk(node.annotation)):
            node.annotation = None
        return node

    def visit_Expr(self, node):
        call = node.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id in {"logger", "logging", "LOG"}
                and call.func.attr in {"debug", "info", "warning"} and not call.keywords and len(call.args) == 1):
            return node
        message = call.args[0]
        if isinstance(message, ast.Constant) and isinstance(message.value, str):
            return None
        if isinstance(message, ast.JoinedStr):
            # Forge sometimes pops quantization metadata inside a log message.
            # Keep every interpolated expression, conversion and format spec.
            message.values = [part for part in message.values if not isinstance(part, ast.Constant)]
        return node


class _ModelStructure(_Structure):
    """Keep cleanup in its reviewed block, after model release and state resets."""

    @staticmethod
    def _cleanup(body):
        # Match complete statements, including the absence of arguments. Use
        # the original cache-first order for comparison with older revisions.
        if _syntax(body[-2:]) == _CLEANUP:
            body[-2:] = reversed(body[-2:])

    def visit_FunctionDef(self, node):
        node = super().visit_FunctionDef(node)
        if node.name == "unload_model_weights":
            self._cleanup(node.body)
        elif node.name == RELOAD:
            for statement in node.body:
                if isinstance(statement, ast.If):
                    self._cleanup(statement.body)
        return node

    def visit_Expr(self, node):
        call = node.value
        if (isinstance(call, ast.Call) and _syntax(call.func) == _TIMER_RECORD
                and len(call.args) == 1 and not call.keywords
                and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)):
            # Keep the timing boundary, ignore only its literal display label.
            call.args[0].value = ""
        return super().visit_Expr(node)


class _ProcessingStructure(_Structure):
    def visit_If(self, node):
        # A stricter skip condition can only route more Hires requests through
        # Forge's normal reload path. Both branches must still match in full.
        test = node.test
        if (isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And)
                and _syntax(test.values[0]) == _UPSCALE
                and all(_read_only_guard(extra) for extra in test.values[1:])):
            node.test = test.values[0]
        return self.generic_visit(node)

    def visit_Return(self, node):
        # The wrapper preserves extra cache settings. Require the entire
        # reviewed tuple in its original order before any new option reads.
        if isinstance(node.value, ast.Tuple):
            fields = node.value.elts
            while (fields and isinstance(fields[-1], ast.Attribute)
                   and isinstance(fields[-1].value, ast.Name) and fields[-1].value.id in {"self", "opts"}):
                fields.pop()
        return node


def _fingerprint(tree, names, *, structural=False):
    """Hash the normalized definitions in the order given by the space-separated names."""
    nodes = [_definition(tree, name) for name in names.split()]
    if structural:
        if names in (RELOAD, UNLOAD):
            visitor = _ModelStructure()
        elif names == PROCESSING:
            visitor = _ProcessingStructure()
        else:
            visitor = _Structure()
        nodes = [visitor.visit(deepcopy(node)) for node in nodes]
    definitions = tuple(_syntax(node) for node in nodes)
    return sha256(repr(definitions).encode("utf-8")).hexdigest()


def _accepts_request(node, positional_count=1):
    """Check that the synchronous helper accepts Forge's positional arguments."""
    if not isinstance(node, ast.FunctionDef):
        return False
    args = node.args
    positional = len(args.posonlyargs) + len(args.args)
    return positional >= positional_count and positional - len(args.defaults) <= positional_count and None not in args.kw_defaults


def supports(root, feature, hooks):
    """Check selected definitions and log the first incompatible hook group."""
    from . import LOG

    trees = {}
    for path, names, *accepted in hooks:
        try:
            if path not in trees:
                trees[path] = ast.parse((root / path).read_text(encoding="utf-8-sig"))
            tree = trees[path]
            if names == PROCESSING:
                # The reviewed batched caller passes the group even when it is None.
                caller = _definition(tree, "process_images")
                batched = isinstance(caller, ast.FunctionDef) and any(
                    arg.arg == "conditioning_group" for arg in caller.args.kwonlyargs
                )
                for helper, count in (("manage_model_and_prompt_cache", 1), ("process_images_inner", 2 if batched else 1)):
                    try:
                        valid = _accepts_request(_definition(tree, helper), count)
                    except LookupError:
                        valid = False
                    if not valid:
                        LOG.warning("%s is unavailable: expected %s to accept %d positional arguments in %s.",
                                    feature, helper, count, path)
                        return False
            if _fingerprint(tree, names) in accepted:
                continue
            shape = _fingerprint(tree, names, structural=True)
            if shape in accepted or "structure:" + shape in accepted:
                LOG.warning("%s: unrecognized Forge hook in %s (%s). Structural checks passed for this group.",
                            feature, path, names)
                continue
        except (OSError, UnicodeError, SyntaxError, LookupError, ValueError, RecursionError):
            pass
        LOG.warning("%s is unavailable: Forge hook changed in %s (%s).", feature, path, names)
        return False
    return True


# Reviewed against upstream 22505e9, 223b937, 69db0b8, 16c5cef4, 1619d0db, 9d428d48, ba4a6d03 and 137a0bb8.
PREAD_HOOKS = (
    (
        "backend/utils.py",
        "load_torch_file",
        "fd63ff93851ddde1684ee5ae55a93899a54240ec8d24868818a69c1bf16ee14b",
        "4e070f066dc8ed233a09cc402068d2fa0c2409b2606fb87a6aa36558b23270c8",  # 16c5cef4
        "structure:a7cef6345a0491fc55e4c32453ca8bf7b82ac5f8789acfa7be020e2367e49bf1",  # 9d428d48
        "structure:984d52029a81d2b8c5d0fe7fbd12e2ab11a8b55398bce3cb19ab53649aca3deb",  # 69db0b8
    ),
)


POLICY_HOOKS = (
    (
        "backend/loader.py",
        "forge_loader",
        "78bb1c2e2b0e2914f7dc2363493aaf488c585fa8d218a7f8cdd0ca84d2c4394a",
        "structure:55dc28237ffac2a9a682f22e750ccec160730e1505424d78c6348de264f3fd12",  # 9d428d48
    ),
    (
        "modules/sd_models.py",
        RELOAD,
        "96833ace023a7ef2bb86a7fc9353c48eb4de0d6cc408f827f3253ecbf61fdee6",
        "af02f5d1716d73a447f8a3b17bc93be4d05c2c63ee079884887a0d5d93fcfcb6",  # ba4a6d03
        "structure:29cd98efdc5331a7dfd729057240b470341c66f65738b62223c5dd1e2267112f",  # both cleanup orders
    ),
)


STAGING_HOOKS = (
    (
        "backend/loader.py",
        "load_huggingface_component split_state_dict _load_unet _load_diffuser",
        "9bb95205951561a4ae2f3f7d1f9b49a5f4cfcb56ebaf249a8f20860aab5bbede",  # 22505e9
        "105f5fc7c7403dca8e4164d1857fecf457f0dba5d5ceaa883401f848a2649a9c",  # 223b937, 69db0b8
        "4081340a825d6a30d09a9b9f91b6f54539d39a22cff21c9f449fc33b3a986aaa",  # 16c5cef4
        "structure:93b5e4c707c5fa7c7f510afba1e962f3cfc27c3a49c7111c107b10081d83a736",  # 9d428d48
        "structure:574c020862246e31d7c0db446b3ef0e21972a4b90a5ffd2f90e58fcd07ec1aec",  # 69db0b8
        "structure:60a25199aef1e1acdcaad38d19b3e08f9ddb75376788534bf52db50171f1a568",  # 22505e9
    ),
    (
        "backend/operations.py",
        "using_forge_operations ForgeOperations",
        "988ece28e04d118857ab5b8af2116ba7c418fd4023edbe686d3b07880a50aecf",
        "029c59ba2640946b1e3041303316bb5a1220d1c6fec5a8bde301203c435d0003",  # 16c5cef4
        "structure:d527a5a47d9e63308b974ddac30bfa4a8d92bdebacf7f6742ba7cc5ce7aad936",  # 9d428d48
        "structure:e6090c34e5f57726326cc7bd29943fd0434afea462bae4a477b41672ede02b57",  # 69db0b8
    ),
    (
        "backend/state_dict.py",
        "load_state_dict",
        "67524b3890611a8ec50714657de181bb72a160697dfe1a17692dcdfb54758985",
        "a34d74001a784a19d3d6ee2c2f8f44ed1e946d2f5d31a67be476189c148f364b",  # 16c5cef4
        "structure:d920b5c5c6f2bf7bcdd93dad6b027726d5b96e016f88b5b8d219f25f9d9517ad",  # 9d428d48
        "structure:0b2735e6187c0f55da0d991676c353adaf732195523a09ddd1f3b3b72291e086",  # 69db0b8
    ),
    (
        "backend/memory_management.py",
        "load_models_gpu LoadedModel.model_unload",
        "4ebe482206be113661e389faf30019dd0e070a6ca9fff7bf0b465be7f082e997",
        "structure:2c361aa371cbe59b7435b02a61d874a1bf993a3d7f5f4b70fb85e9b21cc3361c",  # 9d428d48
    ),
    (
        "backend/patcher/base.py",
        "ModelPatcher.model_patches_models ModelPatcher.load ModelPatcher.unpatch_model",
        "e72ad6e315d1ae24ce0708f98cd1528625c6a3b02a2b5f4903720698d4fd291d",  # 22505e9, 223b937
        "06857663d5b630dd0586de42c91d0f9b12ddeedfc45660a6cfe69a0f51b0e0cb",  # 69db0b8
        "61e6be2d388bdf048124fac951dff05d70962e35b5cfe5752bbe1488f36e9536",  # 16c5cef4
    ),
    (
        "backend/patcher/unet.py",
        "UnetPatcher.__init__ UnetPatcher.clone",
        "46adaa1b6f9ab3a108f59ccd1c512733618ecb9b9a69f39c0e8cf79a543af938",
    ),
    (
        "backend/patcher/vae.py",
        "VAE.__init__ VAE.encode VAE.decode VAE.encode_tiled VAE.decode_tiled",
        "49bdf0d45c6793bfd3d08ccef619b91fcefc17945d2ed299b45a37ccd4c9abff",
        "structure:9433ce0b912064a3bdb508f71b3aa9d25273aa7052e7b67baa7a523241504109",  # 9d428d48
    ),
    (
        "modules/processing.py",
        PROCESSING,
        "952b958c2f4eeb3531849fd6e4f85d702401094f98996943dff320e9fb1431bc",
        "b7a9e281266d486494fee08c8867b91d4681206a882b3171abf86de20921518e",  # 1619d0db
        "b1050e6164a797889e9bd2d6a8baea4cb32e369e92c4afd650a1c4c57fb15396",  # 9d428d48
        "structure:dfcd1c4aec25bcee22a3ecb191ee7c556c5d4666b0386718d4602805f73ce15c",  # 9d428d48
        "b4bd6ba393da4c7d37f99841c9736aa8bac639c11c5f3fb8b969441ad3904732",  # 137a0bb8
        "structure:1e3c8a7e2c8b3ec78c1879f710534b8255457a027a897518b757923513f563a5",  # 137a0bb8
        "structure:a56757c27adeb071711907887c4a398aece5e35a8d5c92c20e416e98973ce48f",  # 16c5cef4
    ),
    (
        "modules/sd_models.py",
        UNLOAD,
        "96c0ab46aca1d35cfb828b29ba4600d5aa9a57eb2c2ea7fd7b508199f80b4fc4",
        "8fc68ab3760fca5e60847bc7f467b8ebbb5dcf3d355859f58f75c1ece43c9ccd",  # ba4a6d03
    ),
    (
        "modules/sd_samplers_common.py",
        "apply_refiner single_sample_to_image",
        "30d38aecf2a5c898d3893ab83be19cff929b9f9e54ea080e278b782428bcbaa9",
        "structure:cfa6cccb1564efa53510221d1c2ef748a5f0a6b476353ddfc369091b431850c2",  # 9d428d48
    ),
)


CONDITIONING_HOOKS = (
    (
        "modules/processing.py",
        "StableDiffusionProcessing.setup_conds",
        "e92580a0696c456a2d4f0ca82d70e562bfe95c15b88cb9d5f1b0eaaa3437209b",
        "structure:e6e0226d9ce8a69e086462cf9a0ecd0663d65ea28f1394a76dd696088e970181",  # 9d428d48
        "d8fa6c510aaa87d7e9fd8f4a7548f664bb3f96c9dbf4ba4571c63df94ad242b0",  # 137a0bb8
        "structure:ee8c358330e64118b619cc16ee047960eaf167dfce244a4de1bed212d2b6bedb",  # 137a0bb8
    ),
)


MANUAL_CAST = (
    "backend/operations.py",
    "weights_manual_cast",
    "bc6d76742a33b67e5b7a95e50b22783da958d321b53ceda6a8c655491a4e46e7",
    "structure:e3d6264e69c6f2b48f96eced345366f86aed752513d150d0ccf200b50137e50e",  # 9d428d48
)


DISK_HOOKS = (
    MANUAL_CAST,
    (
        "backend/operations.py",
        "get_weight_and_bias",
        "420adefc561cc6907c0d71c41bbcfabe93491a3b205e7be1d87be69ecc133669",
        "structure:b37a236f85161dc73d0824447575ad3f6e9c458bc0ab3bd209e4be30230053f2",  # 9d428d48
    ),
    (
        "backend/patcher/base.py",
        "LowVramPatch ModelPatcher._load_list ModelPatcher.model_size ModelPatcher.clone",
        "c36e92138c48aa09ace2204e962cf0a4d2977fe6849fac6d571527de1e7fad7c",
        "structure:e099245a2d0507bc751d2c5e9b25827d61fa9f0b998239a2127cc23de5ea6355",  # 9d428d48
    ),
)


PREFETCH_HOOKS = (
    MANUAL_CAST,
    (
        "backend/memory_management.py",
        "cast_to",
        "300c490796d93a8ce91b70a97ba27a37d76e05fce15d450660146025eb4217dd",
        "structure:4e2161b71e053b2eb5df5b792b1961cca8f3f6c03c39097905ce8def7faa26da",  # 9d428d48
    ),
)
