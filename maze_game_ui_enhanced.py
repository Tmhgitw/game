
import pygame
import pickle
import time
import random
import os
from maze_config import *  # 仍需要导入常量，但 OBSTACLES 将从文件读取

# Pygame 初始化
pygame.init()
pygame.font.init()

# 加载 Q 表和迷宫配置
def load_q_table():
    try:
        with open("q_table_double.pkl", "rb") as f:
            data = pickle.load(f)
            return data["Q1"], data["Q2"], data["OBSTACLES"], data["START"], data["END"], data["GRID_SIZE"]
    except FileNotFoundError:
        print("错误：未找到 q_table_double.pkl 文件！请先运行 double_q_learning_agent.py 训练。")
        exit()

Q1, Q2, OBSTACLES, START, END, GRID_SIZE = load_q_table()

# 窗口尺寸
CELL_SIZE = 80
WINDOW_WIDTH = GRID_SIZE * CELL_SIZE
WINDOW_HEIGHT = GRID_SIZE * CELL_SIZE + 180
screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
pygame.display.set_caption(f"Double Q-Learning Maze Game ({GRID_SIZE}x{GRID_SIZE})")

# 颜色定义
BACKGROUND = (240, 240, 240)
GRID_COLOR = (100, 100, 100)
START_COLOR = (0, 200, 0)
END_COLOR = (200, 0, 0)
OBSTACLE_COLOR = (80, 80, 80)
AGENT_COLOR = (0, 100, 255)
INFO_BG = (220, 220, 220)
TEXT_COLOR = (50, 50, 50)
SHADOW_COLOR = (120, 120, 120)

# 字体
try:
    font_large = pygame.font.Font(None, 40)
    font_medium = pygame.font.Font(None, 30)
    font_small = pygame.font.Font(None, 24)
except:
    font_large = pygame.font.Font(None, 40)
    font_medium = pygame.font.Font(None, 30)
    font_small = pygame.font.Font(None, 24)

ACTION_NAMES = {0: "Up", 1: "Down", 2: "Left", 3: "Right"}

# 辅助函数
def draw_text_with_shadow(text, font, color, x, y, shadow_color=SHADOW_COLOR):
    shadow = font.render(text, True, shadow_color)
    screen.blit(shadow, (x+2, y+2))
    text_surf = font.render(text, True, color)
    screen.blit(text_surf, (x, y))

def draw_maze():
    screen.fill(BACKGROUND)
    for x in range(GRID_SIZE + 1):
        pygame.draw.line(screen, GRID_COLOR, (x*CELL_SIZE, 0), (x*CELL_SIZE, GRID_SIZE*CELL_SIZE), 2)
        pygame.draw.line(screen, GRID_COLOR, (0, x*CELL_SIZE), (GRID_SIZE*CELL_SIZE, x*CELL_SIZE), 2)
    # 起点
    pygame.draw.rect(screen, START_COLOR, (START[1]*CELL_SIZE, START[0]*CELL_SIZE, CELL_SIZE, CELL_SIZE))
    # 终点
    pygame.draw.rect(screen, END_COLOR, (END[1]*CELL_SIZE, END[0]*CELL_SIZE, CELL_SIZE, CELL_SIZE))
    # 障碍物
    for (x, y) in OBSTACLES:
        pygame.draw.rect(screen, OBSTACLE_COLOR, (y*CELL_SIZE, x*CELL_SIZE, CELL_SIZE, CELL_SIZE))
    # 信息栏背景
    pygame.draw.rect(screen, INFO_BG, (0, GRID_SIZE*CELL_SIZE, WINDOW_WIDTH, WINDOW_HEIGHT - GRID_SIZE*CELL_SIZE))

def draw_heatmap():
    for x in range(GRID_SIZE):
        for y in range(GRID_SIZE):
            state = (x, y)
            if state == START or state == END or state in OBSTACLES:
                continue
            combined = [Q1[state][i] + Q2[state][i] for i in range(4)]
            max_q = max(combined)
            # 简单起见，固定范围
            norm_q = (max_q + 50) / 80.0
            norm_q = max(0.0, min(1.0, norm_q))
            color = (int(255 * norm_q), int(100 + 155 * (1 - norm_q)), 100)
            s = pygame.Surface((CELL_SIZE, CELL_SIZE))
            s.set_alpha(150)
            s.fill(color)
            screen.blit(s, (y*CELL_SIZE, x*CELL_SIZE))

def draw_agent(state):
    x, y = state
    center_x = y * CELL_SIZE + CELL_SIZE // 2
    center_y = x * CELL_SIZE + CELL_SIZE // 2
    pygame.draw.circle(screen, AGENT_COLOR, (center_x, center_y), CELL_SIZE // 3)

def draw_info(state, action, reward, mode, player_score=None, player_steps=None, best_ai_score=None):
    y_base = GRID_SIZE * CELL_SIZE + 10
    draw_text_with_shadow(f"State: {state}", font_medium, TEXT_COLOR, 20, y_base)
    action_text = ACTION_NAMES.get(action, "None") if action is not None else "None"
    draw_text_with_shadow(f"Action: {action_text}", font_medium, TEXT_COLOR, 20, y_base + 35)
    draw_text_with_shadow(f"Reward: {reward}", font_medium, TEXT_COLOR, 300, y_base)

    mode_text = "Auto (AI)" if mode == "auto" else "Manual (You)"
    draw_text_with_shadow(f"Mode: {mode_text}   M:切换   H:热力图", font_small, TEXT_COLOR, 20, y_base + 70)

    y3 = y_base + 100
    if mode == "manual" and player_score is not None:
        draw_text_with_shadow(f"Your Score: {player_score}   Steps: {player_steps}", font_small, TEXT_COLOR, 20, y3)
    elif mode == "auto" and best_ai_score is not None:
        draw_text_with_shadow(f"AI Best Score: {best_ai_score}", font_small, TEXT_COLOR, 20, y3)

def choose_best_action_double(state):
    combined = [Q1[state][i] + Q2[state][i] for i in range(4)]
    max_q = max(combined)
    best_actions = [a for a, q in enumerate(combined) if q == max_q]
    return random.choice(best_actions)

def game_loop():
    current_state = START
    mode = "auto"
    show_heatmap = False
    clock = pygame.time.Clock()
    running = True

    player_score = 0
    player_steps = 0
    best_ai_score = -50  # 可根据训练结果调整

    auto_timer = 0
    AUTO_INTERVAL = 500

    last_action = None
    last_reward = 0

    while running:
        dt = clock.tick(60)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                print(f"Key pressed: {event.key}")  # 调试用
                if event.key == pygame.K_m or event.key == 109:
                    mode = "manual" if mode == "auto" else "auto"
                    print(f"Switched to {mode} mode")
                    if mode == "manual":
                        current_state = START
                        player_score = 0
                        player_steps = 0
                        last_action = None
                        last_reward = 0
                elif event.key == pygame.K_h or event.key == 104:
                    show_heatmap = not show_heatmap
                    print(f"Heatmap: {show_heatmap}")

                if mode == "manual" and event.key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
                    key_to_action = {
                        pygame.K_UP: 0,
                        pygame.K_DOWN: 1,
                        pygame.K_LEFT: 2,
                        pygame.K_RIGHT: 3
                    }
                    action = key_to_action[event.key]
                    dx, dy = ACTION_MAP[action]
                    next_state = (current_state[0] + dx, current_state[1] + dy)
                    if not is_valid_state(next_state) or next_state in OBSTACLES:
                        next_state = current_state
                    reward = get_reward(next_state, END, OBSTACLES)
                    player_score += reward
                    player_steps += 1
                    current_state = next_state
                    last_action = action
                    last_reward = reward

                    if current_state == END:
                        win_surf = font_large.render(f"You Win! Score: {player_score} Steps: {player_steps}", True, END_COLOR)
                        win_rect = win_surf.get_rect(center=(WINDOW_WIDTH//2, GRID_SIZE*CELL_SIZE + 140))
                        screen.blit(win_surf, win_rect)
                        pygame.display.flip()
                        time.sleep(2)
                        current_state = START
                        player_score = 0
                        player_steps = 0
                        last_action = None
                        last_reward = 0

        if mode == "auto":
            auto_timer += dt
            if auto_timer >= AUTO_INTERVAL:
                auto_timer = 0
                action = choose_best_action_double(current_state)
                dx, dy = ACTION_MAP[action]
                next_state = (current_state[0] + dx, current_state[1] + dy)
                if not is_valid_state(next_state) or next_state in OBSTACLES:
                    next_state = current_state
                reward = get_reward(next_state, END, OBSTACLES)
                current_state = next_state
                last_action = action
                last_reward = reward

                if current_state == END:
                    win_surf = font_large.render("AI Reached Goal! Restarting...", True, END_COLOR)
                    win_rect = win_surf.get_rect(center=(WINDOW_WIDTH//2, GRID_SIZE*CELL_SIZE + 140))
                    screen.blit(win_surf, win_rect)
                    pygame.display.flip()
                    time.sleep(2)
                    current_state = START

        draw_maze()
        if show_heatmap:
            draw_heatmap()
        draw_agent(current_state)

        if mode == "auto":
            draw_info(current_state, last_action, last_reward, mode, best_ai_score=best_ai_score)
        else:
            draw_info(current_state, last_action, last_reward, mode,
                      player_score, player_steps, best_ai_score)

        pygame.display.flip()

    pygame.quit()

if __name__ == "__main__":
    print(f"启动增强版迷宫游戏 UI ({GRID_SIZE}x{GRID_SIZE})")
    print(f"当前迷宫障碍物: {OBSTACLES}")
    print("按 M 切换自动/手动模式")
    print("按 H 切换热力图显示")
    game_loop()