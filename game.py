import pygame
import random
import numpy as np

pygame.init()

# Colors
WHITE = (255, 255, 255)
RED = (200, 0, 0)
GREEN = (0, 200, 0)
BLACK = (0, 0, 0)

class SnakeGame:
    def __init__(self, w=200, h=200, block_size=20):
        self.w = w
        self.h = h
        self.block_size = block_size   # ✅ use consistent name
        self.display = pygame.display.set_mode((w, h))
        pygame.display.set_caption("Snake RL")
        self.clock = pygame.time.Clock()
        self.reset()


    def reset(self):
        self.snake = [(self.w//2, self.h//2)]
        self.direction = random.choice([(0,-1),(0,1),(-1,0),(1,0)])
        self.spawn_food()
        self.score = 0
        self.speed = 5  # start slow
        return self.get_state()

    def spawn_food(self):
        self.food = (
        random.randrange(0, self.w, self.block_size),
        random.randrange(0, self.h, self.block_size)
    )
        while self.food in self.snake:
            self.food = (random.randrange(0, self.w, self.block_size),
                         random.randrange(0, self.h, self.block_size))

    def step(self, action):
        directions = [(0,-1),(1,0),(0,1),(-1,0)]  # up, right, down, left
        idx = directions.index(self.direction)
        if action == 1: 
            idx = (idx + 1) % 4   # turn right
        elif action == 2: 
            idx = (idx - 1) % 4   # turn left
        self.direction = directions[idx]
    
        x, y = self.snake[0]
        dx, dy = self.direction
        new_head = (x + dx*self.block_size, y + dy*self.block_size)
    
        reward = 0
        done = False
    
        # crash check (into wall or itself)
        if (new_head in self.snake) or (new_head[0] < 0 or new_head[0] >= self.w) or (new_head[1] < 0 or new_head[1] >= self.h):
            reward = -10
            done = True
            return self.get_state(), reward, done
    
        # insert new head
        self.snake.insert(0, new_head)
    
        # check food
        if new_head == self.food:
            reward = 10
            self.score += 1
            self.spawn_food()
            self.speed = min(20, 5 + self.score // 2)  # snake gets faster
        else:
            self.snake.pop()
    
        # ✅ reward shaping: encourage moving toward food
        old_dist = abs(x - self.food[0]) + abs(y - self.food[1])
        new_dist = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])
    
        if new_dist < old_dist:
            reward += 1   # closer to food
        else:
            reward -= 1   # farther from food
    
        return self.get_state(), reward, done

    def get_state(self):
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food

        # Relative position of food
        food_dx = food_x - head_x
        food_dy = food_y - head_y

        # Direction snake is moving
        dir_l = self.direction == (-1, 0)
        dir_r = self.direction == (1, 0)
        dir_u = self.direction == (0, -1)
        dir_d = self.direction == (0, 1)

        # Danger checks
        danger_l = (head_x - self.block_size, head_y) in self.snake or head_x <= 0
        danger_r = (head_x + self.block_size, head_y) in self.snake or head_x >= self.w - self.block_size
        danger_u = (head_x, head_y - self.block_size) in self.snake or head_y <= 0
        danger_d = (head_x, head_y + self.block_size) in self.snake or head_y >= self.h - self.block_size

        state = [
            danger_l, danger_r, danger_u, danger_d,
            dir_l, dir_r, dir_u, dir_d,
            food_dx / self.w,   # normalize relative to screen size
            food_dy / self.h
        ]

        return state


        def danger_at(dir):
            nx, ny = head_x + dir[0]*self.block_size, head_y + dir[1]*self.block_size
            return (nx < 0 or nx >= self.w or ny < 0 or ny >= self.h or (nx, ny) in self.snake)

        directions = [(0,-1),(1,0),(0,1),(-1,0)]
        idx = directions.index(self.direction)
        danger_straight = danger_at(directions[idx])
        danger_right = danger_at(directions[(idx+1)%4])
        danger_left = danger_at(directions[(idx-1)%4])

        food_left = self.food[0] < head_x
        food_right = self.food[0] > head_x
        food_up = self.food[1] < head_y
        food_down = self.food[1] > head_y

        return np.array([
            danger_straight, danger_right, danger_left,
            food_left, food_right, food_up, food_down,
            dx, dy
        ], dtype=int)

    def render(self):
        self.display.fill(BLACK)
        for (x, y) in self.snake:
            pygame.draw.rect(self.display, GREEN, (x, y, self.block_size, self.block_size))
        pygame.draw.rect(self.display, RED, (self.food[0], self.food[1], self.block_size, self.block_size))
        pygame.display.flip()
        self.clock.tick(self.speed)  # dynamic speed
