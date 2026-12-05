from terratorch.registry import BACKBONE_REGISTRY

model_name = "timm_prithvi_eo_v2_300"

print("Modelo disponible:", model_name in BACKBONE_REGISTRY)

model = BACKBONE_REGISTRY.build(
    model_name,
    pretrained=True
)

print("Modelo instanciado:", type(model))

# Comprobación de patch_size en el backbone y en patch_embed (si existe)
backbone_patch_size = getattr(model, "patch_size", None)
print("getattr(model, 'patch_size'):", backbone_patch_size, "| tipo:", type(backbone_patch_size))

patch_embed = getattr(model, "patch_embed", None)
if patch_embed is not None:
    embed_patch_size = getattr(patch_embed, "patch_size", None)
    print("getattr(model.patch_embed, 'patch_size'):", embed_patch_size, "| tipo:", type(embed_patch_size))