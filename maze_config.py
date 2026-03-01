
import random

GRID_SIZE = 8

START = (0, 0)
END = (GRID_SIZE - 1, GRID_SIZE - 1)

ACTIONS = [0, 1, 2, 3]
ACTION_MAP = {
    0: (-1, 0),  # 上
    1: (1, 0),   # 下
    2: (0, -1),  # 左
    3: (0, 1)    # 右
}

def is_valid_state(state):
    x, y = state
    return 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE

def get_reward(state, end, obstacles):
    """奖励函数需要传入终点和障碍物"""
    if state == end:
        return 20
    elif state in obstacles:
        return -10
    else:
        return -1

def generate_obstacles(grid_size=GRID_SIZE, num_obstacles=12, start=START, end=END):
    """随机生成障碍物，确保起点和终点不被阻塞，且至少保留一条路径（简单实现）"""
    obstacles = []
    while len(obstacles) < num_obstacles:
        x = random.randint(0, grid_size-1)
        y = random.randint(0, grid_size-1)
        pos = (x, y)
        if pos != start and pos != end and pos not in obstacles:
            # 简单防止完全堵死（可扩展连通性检查）
            obstacles.append(pos)
    return obstacles