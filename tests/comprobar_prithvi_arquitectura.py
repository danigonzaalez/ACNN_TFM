
import gc
import torch

from terratorch.registry import BACKBONE_REGISTRY

MODEL_NAME = "timm_prithvi_eo_v2_300"
BANDS = ["RED", "GREEN", "BLUE", "NIR_NARROW"]
NECK_INDICES = [5, 11, 17, 23]
INPUT_SIZE = 224


def inspect_backbone(return_interm_layers=None):

    print("\n" + "=" * 70)
    print(f"TEST: return_interm_layers={return_interm_layers}")
    print("=" * 70)

    build_kwargs = {
        "pretrained": False,
        "bands": BANDS,
    }

    if return_interm_layers is not None:
        build_kwargs["return_interm_layers"] = return_interm_layers

    try:
        model = BACKBONE_REGISTRY.build(MODEL_NAME, **build_kwargs)
        model.eval()
        print("\n[OK] Backbone instanciado:", type(model))

    except Exception as e:
        print("\n[ERROR] No se pudo instanciar:", repr(e))
        return

    # --------------------------------------------------
    # 1. Backbone attributes
    # --------------------------------------------------

    print("\n--- BACKBONE ATTRIBUTES ---")

    out_channels = getattr(model, "out_channels", None)
    print("out_channels:", out_channels)

    if out_channels is not None:
        print("len(out_channels):", len(out_channels))

        valid_indices = all(
            0 <= i < len(out_channels) for i in NECK_INDICES
        )
        print("NECK_INDICES válidos:", valid_indices)

    embed_dim = getattr(model, "embed_dim", None)
    print("embed_dim:", embed_dim)

    patch_size = getattr(model, "patch_size", None)
    print("patch_size:", patch_size)

    patch_embed = getattr(model, "patch_embed", None)
    if patch_embed is not None:
        print("patch_embed.patch_size:",
              getattr(patch_embed, "patch_size", None))

    # --------------------------------------------------
    # 2. Forward pass
    # --------------------------------------------------

    print("\n--- FORWARD PASS ---")

    x = torch.randn(1, len(BANDS), INPUT_SIZE, INPUT_SIZE)

    try:
        with torch.no_grad():
            try:
                output = model(x)
            except Exception as e:
                print("Forward 4D falló:", repr(e))
                print("Intentando formato 5D...")
                output = model(x.unsqueeze(2))

        if isinstance(output, dict):
            feats = list(output.values())
        elif isinstance(output, (list, tuple)):
            feats = list(output)
        else:
            feats = [output]

        print("\nTipo de salida:", type(output))
        print("Número de features:", len(feats))

        for i, feat in enumerate(feats):
            print(f"  Feature {i}: {tuple(feat.shape)}")

        # --------------------------------------------------
        # 3. Check selected features
        # --------------------------------------------------

        print("\n--- NECK INDICES CHECK ---")

        if len(feats) > max(NECK_INDICES):
            selected_feats = [feats[i] for i in NECK_INDICES]
            print("[OK] Se pueden seleccionar las 4 features.")

            for i, feat in zip(NECK_INDICES, selected_feats):
                print(f"  Feature {i}: {tuple(feat.shape)}")
        else:
            print("[ERROR] No hay suficientes features.")
            print("Necesarias:", max(NECK_INDICES) + 1)
            print("Disponibles:", len(feats))

    except Exception as e:
        print("\n[ERROR] Forward fallido:", repr(e))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if MODEL_NAME not in BACKBONE_REGISTRY:
    raise ValueError(f"{MODEL_NAME} no está registrado.")

print("Modelo disponible:", MODEL_NAME)

# Test 1: comportamiento por defecto
inspect_backbone(return_interm_layers=None)

# Test 2: comportamiento con return_interm_layers=True
inspect_backbone(return_interm_layers=True)
