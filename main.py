from game import SnakeGame
from agent import DQNAgent

if __name__ == "__main__":
    game = SnakeGame()
    state_dim = len(game.get_state())
    action_dim = 3  # straight, right, left
    agent = DQNAgent(state_dim, action_dim)

    episodes = 500
    for ep in range(episodes):
        state = game.reset()
        done = False
        total_reward = 0
        while not done:
            action = agent.act(state)
            next_state, reward, done = game.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state
            total_reward += reward

            # render snake with updated speed
            game.render()

        agent.update_epsilon()
        if ep % 20 == 0:
            agent.update_target()

        print(f"Episode {ep}, Score: {game.score}, Length: {len(game.snake)}, Speed: {game.speed}, Reward: {total_reward}, Epsilon: {agent.epsilon:.3f}")
