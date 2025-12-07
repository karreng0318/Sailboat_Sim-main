import numpy as np
class Obstacle_Object:
    def __init__(self, init_pos=(0.0, 0.0), init_vel=(0.0, 0.0),radius=0.5, type="circle", color=(255,0,0),acc = (0.0,0.0)):
        self.vel = init_vel
        self.pos = init_pos
        self.init_pos = init_pos
        self.init_vel = init_vel
        self.type = type
        self.color = color
        self.acc = acc
        self.radius = 0.5
    def update_pos(self, dt):
        self.pos = (self.pos[0] + self.vel[0]*dt, self.pos[1] + self.vel[1]*dt)
        self.vel = (self.vel[0] + self.acc[0]*dt, self.vel[1] + self.acc[1]*dt)
    def update_circular_pos(self, radius, angular_velocity, dt):
        # Calculate the angle based on time and angular velocity
        time = ((self.pos[0] - self.init_pos[0])**2 + (self.pos[1] - self.init_pos[1])**2)**0.5 / radius / angular_velocity
        angle = angular_velocity * dt

        # Update position using circular motion equations
        self.pos = (self.init_pos[0] + radius * np.cos(angle),
                    self.init_pos[1] + radius * np.sin(angle))
    def random_reset(self, xlim, ylim, vel_lim):
        self.pos = (np.random.uniform(xlim[0], xlim[1]), np.random.uniform(ylim[0], ylim[1]))
        self.init_pos = self.pos
        self.vel = (np.random.uniform(-vel_lim, vel_lim), np.random.uniform(-vel_lim, vel_lim))
        self.init_vel = self.vel
    def get_pos(self):
        return self.pos
    def get_radius(self):
        return self.radius
    def get_type(self):
        return self.type
    def get_color(self):
        return self.color
    def get_vel(self):
        return self.vel
    def get_acc(self):
        return self.acc


