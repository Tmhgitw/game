
from maze_config import *
import random
import pickle
import numpy as np
import matplotlib.pyplot as plt

# 生成随机障碍物
OBSTACLES = generate_obstacles()
print(f"生成的障碍物: {OBSTACLES}")

class DoubleQLearningAgent:
    def __init__(self, learning_rate=0.1, discount_factor=0.95, epsilon=1.0,
                 epsilon_min=0.01, epsilon_decay=0.995):
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        # 注意：Q表大小仍基于网格，但障碍物会影响奖励和状态转移
        self.Q1 = self._init_q_table()
        self.Q2 = self._init_q_table()

    def _init_q_table(self):
        q_table = {}
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                q_table[(x, y)] = [0.0 for _ in ACTIONS]
        return q_table

    def choose_action(self, state, training=True):
        if training and random.uniform(0, 1) < self.epsilon:
            return random.choice(ACTIONS)
        else:
            combined = [self.Q1[state][i] + self.Q2[state][i] for i in range(len(ACTIONS))]
            max_q = max(combined)
            best_actions = [a for a, q in enumerate(combined) if q == max_q]
            return random.choice(best_actions)

    def update_q_value(self, state, action, reward, next_state):
        if random.random() < 0.5:
            if next_state == END:
                target = reward
            else:
                best_action = np.argmax(self.Q1[next_state])
                target = reward + self.gamma * self.Q2[next_state][best_action]
            self.Q1[state][action] += self.alpha * (target - self.Q1[state][action])
        else:
            if next_state == END:
                target = reward
            else:
                best_action = np.argmax(self.Q2[next_state])
                target = reward + self.gamma * self.Q1[next_state][best_action]
            self.Q2[state][action] += self.alpha * (target - self.Q2[state][action])

    def train(self, episodes=3000, verbose=True):
        total_rewards = []
        steps_per_episode = []
        success_count = 0
        success_rates = []

        for ep in range(episodes):
            state = START
            ep_reward = 0
            steps = 0
            max_steps = GRID_SIZE * GRID_SIZE * 2

            while state != END and steps < max_steps:
                action = self.choose_action(state, training=True)
                dx, dy = ACTION_MAP[action]
                next_state = (state[0] + dx, state[1] + dy)

                if not is_valid_state(next_state) or next_state in OBSTACLES:
                    next_state = state

                reward = get_reward(next_state, END, OBSTACLES)  # 传入障碍物
                ep_reward += reward

                self.update_q_value(state, action, reward, next_state)

                state = next_state
                steps += 1

            total_rewards.append(ep_reward)
            steps_per_episode.append(steps)

            if state == END:
                success_count += 1

            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay

            if (ep + 1) % 100 == 0:
                success_rate = success_count / (ep + 1) * 100
                success_rates.append(success_rate)
                if verbose:
                    print(f"Episode {ep+1}/{episodes} | Reward: {ep_reward:.2f} | "
                          f"Epsilon: {self.epsilon:.3f} | Success Rate: {success_rate:.1f}%")

        # 保存 Q 表和对应的障碍物
        with open("q_table_double.pkl", "wb") as f:
            pickle.dump({
                "Q1": self.Q1,
                "Q2": self.Q2,
                "OBSTACLES": OBSTACLES,
                "START": START,
                "END": END,
                "GRID_SIZE": GRID_SIZE
            }, f)
        print(f"训练完成！Q表已保存为 q_table_double.pkl，最终成功率: {success_count/episodes*100:.1f}%")
        return total_rewards, steps_per_episode, success_rates

    def plot_training_curve(self, rewards, steps, success_rates, window=50):
        plt.figure(figsize=(15, 5))

        plt.subplot(1, 3, 1)
        plt.plot(rewards, alpha=0.3, label='Raw Reward')
        if len(rewards) >= window:
            moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(rewards)), moving_avg, 'r-', linewidth=2, label=f'Moving Avg (w={window})')
        plt.xlabel('Episode')
        plt.ylabel('Cumulative Reward')
        plt.title('Training Reward')
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 3, 2)
        plt.plot(steps, alpha=0.3, label='Steps per Episode')
        if len(steps) >= window:
            moving_avg_steps = np.convolve(steps, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(steps)), moving_avg_steps, 'g-', linewidth=2, label=f'Moving Avg (w={window})')
        plt.xlabel('Episode')
        plt.ylabel('Steps')
        plt.title('Steps to Goal')
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 3, 3)
        episodes_x = [100 * (i+1) for i in range(len(success_rates))]
        plt.plot(episodes_x, success_rates, 'b-o')
        plt.xlabel('Episode')
        plt.ylabel('Success Rate (%)')
        plt.title('Success Rate (per 100 episodes)')
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('double_q_training_curves.png')
        plt.show()
        print("训练曲线已保存为 double_q_training_curves.png")

if __name__ == "__main__":
    agent = DoubleQLearningAgent()
    rewards, steps, success_rates = agent.train(episodes=3000)
    agent.plot_training_curve(rewards, steps, success_rates)