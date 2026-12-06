"""Temporary Nucleus material discovery helper."""
from isaaclab.app import AppLauncher
import argparse

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
import omni.client
from isaacsim.storage.native import get_assets_root_path

root = get_assets_root_path()
paths = ["/Isaac/Materials/vMaterials_2", "/Isaac/Materials/Isaac", "/Isaac/Materials/Textures", "/Isaac/Materials/Base/Carpet"]
for path in paths:
    print("LIST", path)
    result, entries = omni.client.list(root + path)
    print(result)
    for entry in entries:
        print(" ", entry.relative_path, entry.flags)
app.close()
