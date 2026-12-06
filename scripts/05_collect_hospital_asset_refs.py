#!/usr/bin/env python3
"""Collect MDL and texture asset paths referenced by local hospital props."""

import argparse
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app


def main():
    from pxr import Sdf, Usd, UsdShade

    root = Path("/home/k/vlm-dog/assets")
    paths = [root / "hospital_local.usda", *sorted((root / "Props").glob("*.usd"))]
    materials = set()
    textures = set()
    by_prop = {}
    for path in paths:
        stage = Usd.Stage.Open(str(path))
        if not stage:
            print(f"[warn] failed: {path}")
            continue
        refs = set()
        prims = list(stage.TraverseAll())
        for prototype in stage.GetPrototypes():
            prims.extend(Usd.PrimRange(prototype))
        for prim in prims:
            if not prim.IsA(UsdShade.Shader):
                continue
            for attr in prim.GetAttributes():
                name = attr.GetName()
                if not name.startswith(("info:mdl", "inputs:")):
                    continue
                value = attr.Get()
                if not isinstance(value, Sdf.AssetPath):
                    continue
                value_path = value.path
                if not value_path or value_path.startswith("http"):
                    continue
                suffix = Path(value_path).suffix.lower()
                normalized = value_path.replace("\\", "/")
                if "../Materials/" in normalized:
                    normalized = "Materials/" + normalized.split("../Materials/", 1)[1]
                elif normalized.startswith("./Materials/"):
                    normalized = normalized[2:]
                resolved = str(root / normalized)
                if suffix == ".mdl":
                    materials.add(normalized)
                elif suffix in {".png", ".jpg", ".jpeg", ".dds", ".exr", ".hdr"}:
                    textures.add(normalized)
                refs.add(normalized)
        by_prop[path.name] = sorted(refs)
    print("[materials]")
    for value in sorted(materials):
        print(value)
    print("[textures]")
    for value in sorted(textures):
        print(value)
    print(f"[counts] materials={len(materials)} textures={len(textures)}")
    with open("/tmp/hospital_asset_refs.json", "w", encoding="utf-8") as file:
        json.dump({"materials": sorted(materials), "textures": sorted(textures), "by_prop": by_prop}, file, indent=2)
    os._exit(0)


if __name__ == "__main__":
    main()
