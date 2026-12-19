"""Compatibility checks for the private Forge Neo functions the extension wraps."""

import ast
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


def _fingerprint(tree, names):
    """Hash the normalized definitions in the order given by the space-separated names."""
    definitions = tuple(_syntax(_definition(tree, name)) for name in names.split())
    return sha256(repr(definitions).encode("utf-8")).hexdigest()


def supports(root, feature, hooks):
    """Check selected definitions and log the first incompatible hook group."""
    from . import LOG

    trees = {}
    for path, names, *accepted in hooks:
        try:
            if path not in trees:
                trees[path] = ast.parse((root / path).read_text(encoding="utf-8-sig"))
            if _fingerprint(trees[path], names) in accepted:
                continue
        except (OSError, UnicodeError, SyntaxError, LookupError, ValueError):
            pass
        LOG.warning("%s is unavailable: Forge hook changed in %s (%s).", feature, path, names)
        return False
    return True


# Reviewed against upstream 22505e9, 223b937 and 69db0b8.
PREAD_HOOKS = (
    (
        "backend/utils.py",
        "load_torch_file",
        "fd63ff93851ddde1684ee5ae55a93899a54240ec8d24868818a69c1bf16ee14b",
    ),
)


POLICY_HOOKS = (
    (
        "backend/loader.py",
        "forge_loader",
        "78bb1c2e2b0e2914f7dc2363493aaf488c585fa8d218a7f8cdd0ca84d2c4394a",
    ),
    (
        "modules/sd_models.py",
        "forge_model_reload",
        "96833ace023a7ef2bb86a7fc9353c48eb4de0d6cc408f827f3253ecbf61fdee6",
    ),
)


STAGING_HOOKS = (
    (
        "backend/loader.py",
        "load_huggingface_component split_state_dict _load_unet _load_diffuser",
        "9bb95205951561a4ae2f3f7d1f9b49a5f4cfcb56ebaf249a8f20860aab5bbede",  # 22505e9
        "105f5fc7c7403dca8e4164d1857fecf457f0dba5d5ceaa883401f848a2649a9c",  # 223b937, 69db0b8
    ),
    (
        "backend/operations.py",
        "using_forge_operations ForgeOperations",
        "988ece28e04d118857ab5b8af2116ba7c418fd4023edbe686d3b07880a50aecf",
    ),
    (
        "backend/state_dict.py",
        "load_state_dict",
        "67524b3890611a8ec50714657de181bb72a160697dfe1a17692dcdfb54758985",
    ),
    (
        "backend/memory_management.py",
        "load_models_gpu LoadedModel.model_unload",
        "4ebe482206be113661e389faf30019dd0e070a6ca9fff7bf0b465be7f082e997",
    ),
    (
        "backend/patcher/base.py",
        "ModelPatcher.model_patches_models ModelPatcher.load ModelPatcher.unpatch_model",
        "e72ad6e315d1ae24ce0708f98cd1528625c6a3b02a2b5f4903720698d4fd291d",  # 22505e9, 223b937
        "06857663d5b630dd0586de42c91d0f9b12ddeedfc45660a6cfe69a0f51b0e0cb",  # 69db0b8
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
    ),
    (
        "modules/processing.py",
        "process_images StableDiffusionProcessing.cached_params",
        "952b958c2f4eeb3531849fd6e4f85d702401094f98996943dff320e9fb1431bc",
    ),
    (
        "modules/sd_models.py",
        "SdModelData unload_model_weights",
        "96c0ab46aca1d35cfb828b29ba4600d5aa9a57eb2c2ea7fd7b508199f80b4fc4",
    ),
    (
        "modules/sd_samplers_common.py",
        "apply_refiner single_sample_to_image",
        "30d38aecf2a5c898d3893ab83be19cff929b9f9e54ea080e278b782428bcbaa9",
    ),
)


CONDITIONING_HOOKS = (
    (
        "modules/processing.py",
        "StableDiffusionProcessing.setup_conds",
        "e92580a0696c456a2d4f0ca82d70e562bfe95c15b88cb9d5f1b0eaaa3437209b",
    ),
)


MANUAL_CAST = (
    "backend/operations.py",
    "weights_manual_cast",
    "bc6d76742a33b67e5b7a95e50b22783da958d321b53ceda6a8c655491a4e46e7",
)


DISK_HOOKS = (
    MANUAL_CAST,
    (
        "backend/operations.py",
        "get_weight_and_bias",
        "420adefc561cc6907c0d71c41bbcfabe93491a3b205e7be1d87be69ecc133669",
    ),
    (
        "backend/patcher/base.py",
        "LowVramPatch ModelPatcher._load_list ModelPatcher.model_size ModelPatcher.clone",
        "c36e92138c48aa09ace2204e962cf0a4d2977fe6849fac6d571527de1e7fad7c",
    ),
)


PREFETCH_HOOKS = (
    MANUAL_CAST,
    ("backend/memory_management.py", "cast_to", "300c490796d93a8ce91b70a97ba27a37d76e05fce15d450660146025eb4217dd"),
)
