class Obstacle_Object:
    def __init__(self, init_pos=(0.0, 0.0), init_vel=(0.0, 0.0),radius=0.5, type="circle", color=(255,0,0),acc = (0.0,0.0)):
        self.vel = init_vel
        self.pos = init_pos
        self.type = type
        self.color = color
        self.acc = acc
        self.radius = 0.5
    def update_pos(self, dt):
        self.pos = (self.pos[0] + self.vel[0]*dt, self.pos[1] + self.vel[1]*dt)
        self.vel = (self.vel[0] + self.acc[0]*dt, self.vel[1] + self.acc[1]*dt)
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


