#!/usr/bin/env python3
"""检查 hospital.usd 的组合结构、加载状态和世界包围盒。"""

import argparse
import collections
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

HOSP = os.environ.get("HOSP_USD", "/home/k/vlm-dog/assets/hospital_local.usda")


def main():
    from pxr import Gf, Sdf, Usd, UsdGeom

    stage = Usd.Stage.Open(HOSP)
    print(f"[input] {HOSP}")
    print(f"[root] {stage.GetRootLayer().identifier}")
    print(f"[default] {stage.GetDefaultPrim().GetPath() if stage.GetDefaultPrim() else '<none>'}")
    print(f"[upAxis] {UsdGeom.GetStageUpAxis(stage)}")
    print(f"[unit] {UsdGeom.GetStageMetersPerUnit(stage)}")

    root = stage.GetPrimAtPath("/Root")
    hospital = stage.GetPrimAtPath("/World/hospital")
    if hospital.IsValid():
        root = hospital
        hospital_root = stage.GetPrimAtPath("/World/hospital/Root")
        if hospital_root.IsValid():
            root = hospital_root

    if os.environ.get("HOSP_ROOT_TEXT") == "1":
        print("\n[root layer]")
        print(stage.GetRootLayer().ExportToString())

    print("[used layers]")
    for layer in stage.GetUsedLayers():
        print(layer.identifier)

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        includedPurposes=[UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
    )
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    type_counts = collections.Counter()
    geometries = []
    for prim in stage.TraverseAll():
        type_counts[prim.GetTypeName()] += 1
        if prim.GetPath().pathString.startswith("/Root/GroundPlane"):
            continue
        bound = bbox_cache.ComputeWorldBound(prim).GetRange()
        if bound.IsEmpty():
            continue
        mn, mx = bound.GetMin(), bound.GetMax()
        size = mx - mn
        center = (mn + mx) * 0.5
        if size.GetLength() < 0.01:
            continue
        geometries.append((prim.GetPath().pathString, prim.GetTypeName(), mn, mx, size, center))

    print("\n[type counts]")
    for type_name, count in type_counts.most_common():
        print(f"{type_name or '<none>'}: {count}")

    if os.environ.get("HOSP_MATERIALS") == "1":
        from pxr import UsdShade

        print("\n[materials]")
        for prim in stage.TraverseAll():
            if not prim.IsA(UsdShade.Material):
                continue
            material = UsdShade.Material(prim)
            surface = material.GetSurfaceOutput()
            source = surface.GetConnectedSource() if surface else None
            shader_path = source[0].GetPath() if source and source[0] else "<none>"
            print(f"{prim.GetPath()} shader={shader_path}")

        print("\n[material bindings]")
        for prim in stage.TraverseAll():
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if material:
                print(f"{prim.GetPath()} type={prim.GetTypeName()} -> {material.GetPath()}")

    def show(title, items):
        print(f"\n[{title}]")
        for path, type_name, mn, mx, size, center in items:
            print(
                f"{path} type={type_name} "
                f"size=({size[0]:.3f},{size[1]:.3f},{size[2]:.3f}) "
                f"min=({mn[0]:.3f},{mn[1]:.3f},{mn[2]:.3f}) "
                f"max=({mx[0]:.3f},{mx[1]:.3f},{mx[2]:.3f}) "
                f"center=({center[0]:.3f},{center[1]:.3f},{center[2]:.3f})"
            )

    show("largest geometry bounds", sorted(geometries, key=lambda item: item[4].GetLength(), reverse=True)[:100])
    show(
        "farthest geometry bounds",
        sorted(geometries, key=lambda item: item[5].GetLength(), reverse=True)[:40],
    )
    name_filter = os.environ.get("HOSP_NAME_FILTER", "").strip().lower()
    if name_filter:
        show(
            f"geometry name filter: {name_filter}",
            [item for item in geometries if name_filter in item[0].lower()],
        )

    print(f"\n[geometry count] {len(geometries)}")
    if geometries:
        mins = [item[2] for item in geometries]
        maxs = [item[3] for item in geometries]
        print(
            "world extents "
            f"x=[{min(v[0] for v in mins):.3f},{max(v[0] for v in maxs):.3f}] "
            f"y=[{min(v[1] for v in mins):.3f},{max(v[1] for v in maxs):.3f}] "
            f"z=[{min(v[2] for v in mins):.3f},{max(v[2] for v in maxs):.3f}]"
        )

    if os.environ.get("HOSP_TRANSFORM_TEST") == "1":
        print("\n[transform tests]")
        tested = 0
        for prim in stage.TraverseAll():
            if prim.GetTypeName() != "Mesh" or "/Section" not in prim.GetPath().pathString:
                continue
            local = bbox_cache.ComputeLocalBound(prim).GetRange()
            matrix = xform_cache.GetLocalToWorldTransform(prim)
            points = []
            for x in (local.GetMin()[0], local.GetMax()[0]):
                for y in (local.GetMin()[1], local.GetMax()[1]):
                    for z in (local.GetMin()[2], local.GetMax()[2]):
                        points.append(matrix.TransformAffine(Gf.Vec3d(x, y, z)))
            tmin = Gf.Vec3d(*(min(point[i] for point in points) for i in range(3)))
            tmax = Gf.Vec3d(*(max(point[i] for point in points) for i in range(3)))
            print(f"{prim.GetPath()} local={local} world={Gf.Range3d(tmin, tmax)}")
            tested += 1
            if tested >= 10:
                break

    if os.environ.get("HOSP_INSTANCE_TEST") == "1":
        print("\n[instance tests]")
        print(f"prototype count: {len(stage.GetPrototypes())}")
        tested = 0
        for child in root.GetChildren():
            if "WallBase" not in child.GetName():
                continue
            print(
                f"{child.GetPath()} type={child.GetTypeName()} "
                f"instance={child.IsInstance()} prototype={child.GetPrototype().GetPath() if child.IsInstance() else '<none>'}"
            )
            prototype = child.GetPrototype()
            if prototype:
                for descendant in Usd.PrimRange(prototype):
                    print(f"  proto {descendant.GetPath()} type={descendant.GetTypeName()}")
            tested += 1
            if tested >= 3:
                break

    if os.environ.get("HOSP_INSTANCE_TRANSFORM") == "1":
        print("\n[instance transforms]")
        tested = 0
        for child in root.GetChildren():
            if not child.IsInstance() or "DoorWall" not in child.GetName():
                continue
            prototype = child.GetPrototype()
            print(f"instance={child.GetPath()} prototype={prototype.GetPath()}")
            print(f"instance matrix={xform_cache.GetLocalToWorldTransform(child)}")
            for mesh in Usd.PrimRange(prototype):
                if mesh.GetTypeName() != "Mesh":
                    continue
                relative = str(mesh.GetPath())[len(str(prototype.GetPath())) + 1 :]
                proxy_path = child.GetPath().AppendPath(Sdf.Path(relative))
                proxy = stage.GetPrimAtPath(proxy_path)
                print(f"  mesh={mesh.GetPath()} proxy={proxy_path} valid={proxy.IsValid()}")
                print(f"  prototype matrix={xform_cache.GetLocalToWorldTransform(mesh)}")
                print(f"  proxy matrix={xform_cache.GetLocalToWorldTransform(proxy)}")
            tested += 1
            if tested >= 2:
                break

    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
