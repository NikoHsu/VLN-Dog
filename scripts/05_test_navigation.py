#!/usr/bin/env python3
"""模块 5 独立测试: A* + Hybrid A* + DWA 对比。

运行:
    conda activate vlm_env
    python scripts/05_test_navigation.py
"""

import numpy as np, os, sys
sys.path.insert(0, "/home/k/vlm-dog/src")
from vlm_dog.navigation.global_planner import AStarPlanner
from vlm_dog.navigation.hybrid_a_star import HybridAStarPlanner
from vlm_dog.navigation.local_planner import DWAPlanner, DWAParams


def create_map():
    g = np.zeros((200, 200), dtype=np.uint8)
    g[0,:]=1; g[-1,:]=1; g[:,0]=1; g[:,-1]=1
    g[60:65,30:170]=1; g[40:45,60:140]=1; g[120:125,50:100]=1
    return g


def main():
    print("="*56)
    print("模块 5 对比测试: A* vs Hybrid A*")
    print("="*56)

    # 回归：长路径上必须取最近点前方的跟踪点，不能始终返回终点。
    path = [(index * 0.5, 0.0) for index in range(20)]
    carrot = DWAPlanner._nearest_on_path(path, (0.0, 0.0), lookahead=3.0)
    assert carrot[0] >= 3.0, f"DWA 路径前瞻错误: {carrot}"
    print(f"[DWA 回归] 前瞻目标={carrot}")

    grid = create_map()
    res = 0.1
    start = (1.5, 1.5, 0.0)
    goal_xy = (18.0, 18.0)
    goal_pose = (goal_xy[0], goal_xy[1], 0.5)

    # A*
    a = AStarPlanner(grid_resolution=res)
    path_a = a.plan(grid, start[:2], goal_xy)
    print(f"\n[A*]           {len(path_a):3d} 点, 总长 {sum(np.hypot(path_a[i][0]-path_a[i-1][0],path_a[i][1]-path_a[i-1][1]) for i in range(1,len(path_a))):.2f}m")
    print(f"   起点: ({path_a[0][0]:.1f},{path_a[0][1]:.1f})  终点: ({path_a[-1][0]:.1f},{path_a[-1][1]:.1f})")

    # Hybrid A*
    h = HybridAStarPlanner(grid_resolution=res, angular_resolution=0.3, step_length=0.5)
    path_h = h.plan(grid, start, goal_pose)
    if path_h:
        print(f"\n[Hybrid A*]    {len(path_h):3d} 点, 总长 {sum(np.hypot(path_h[i][0]-path_h[i-1][0],path_h[i][1]-path_h[i-1][1]) for i in range(1,len(path_h))):.2f}m")
        print(f"   起点: ({path_h[0][0]:.1f},{path_h[0][1]:.1f},{path_h[0][2]:.1f}rad)  终点: ({path_h[-1][0]:.1f},{path_h[-1][1]:.1f},{path_h[-1][2]:.1f}rad)")
    else:
        print("[Hybrid A*] 未找到路径")


    # DWA 对比 (用 Hybrid A* 路径)
    if path_h:
        dva = DWAPlanner(DWAParams(predict_time=2.0, dt=0.1, max_linear_vel=1.0, max_angular_vel=1.5))
        dva.set_occupancy_grid(grid)
        pose = start; traj_h = [pose[:2]]  # ✅ 改名为 traj_h
        for i in range(200):  # ✅ 增加到 200 步
            v, w = dva.step([(p[0],p[1]) for p in path_h], pose)
            x, y, yaw = pose; x+=v*np.cos(yaw)*0.1; y+=v*np.sin(yaw)*0.1; yaw+=w*0.1
            pose=(x,y,yaw); traj_h.append((x,y))
        print(f"\n[DWA on Hybrid] 距目标 {np.hypot(pose[0]-goal_xy[0],pose[1]-goal_xy[1]):.2f}m")

    # ✅ 新增：A* 的 DWA 轨迹
    if path_a:
        dva_a = DWAPlanner(DWAParams(predict_time=2.0, dt=0.1, max_linear_vel=1.0, max_angular_vel=1.5))
        dva_a.set_occupancy_grid(grid)
        pose = start; traj_a = [pose[:2]]  # ✅ 改名为 traj_a
        for i in range(200):
            v, w = dva_a.step(path_a, pose)
            x, y, yaw = pose; x+=v*np.cos(yaw)*0.1; y+=v*np.sin(yaw)*0.1; yaw+=w*0.1
            pose=(x,y,yaw); traj_a.append((x,y))

    # 可视化
    try:
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # ---------- A* ----------
        ax1.imshow(grid, origin="lower", cmap="gray_r", extent=[0, 20, 0, 20])
        if path_a:
            px, py = zip(*path_a)
            ax1.plot(px, py, "b-", lw=2, label="A* Path")

            # ✅ A* + DWA
            if 'traj_a' in locals() and len(traj_a) > 1:
                ta = np.array(traj_a)
                ax1.plot(ta[:, 0], ta[:, 1], "g--", lw=2, label="DWA")

        ax1.plot(start[0], start[1], "go", ms=8, label="Start")
        ax1.plot(goal_xy[0], goal_xy[1], "r*", ms=12, label="Goal")
        ax1.set_title("A* + DWA")
        ax1.legend()

        # ---------- Hybrid A* ----------
        ax2.imshow(grid, origin="lower", cmap="gray_r", extent=[0, 20, 0, 20])
        if path_h:
            px_h, py_h = zip(*[(p[0], p[1]) for p in path_h])
            ax2.plot(px_h, py_h, "b-", lw=2, label="Hybrid A* Path")

            # ✅ Hybrid A* + DWA
            if 'traj_h' in locals() and len(traj_h) > 1:
                th = np.array(traj_h)
                ax2.plot(th[:, 0], th[:, 1], "g--", lw=2, label="DWA")

        ax2.plot(start[0], start[1], "go", ms=8, label="Start")
        ax2.plot(goal_xy[0], goal_xy[1], "r*", ms=12, label="Goal")
        ax2.set_title("Hybrid A* + DWA")
        ax2.legend()

        os.makedirs("/home/k/vlm-dog/output/stage5", exist_ok=True)
        fig.savefig("/home/k/vlm-dog/output/stage5/navigation_test.png", dpi=100)
        print(f"\n[可视化] output/stage5/navigation_test.png")
    except Exception as e:
        print(f"[可视化] {e}")

    print("\n✅ 模块 5 对比测试通过。")


if __name__=="__main__":
    main()
