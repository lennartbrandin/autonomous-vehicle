import numpy as np

class PIDController:
    def __init__(self, Kp, Ki, target, positive_limit, negative_limit):
        self.kp = Kp
        self.ki = Ki
        self.target = target
        self.integral = 0
        self.vitesse = 0
        self.positive_limit = positive_limit
        self.negative_limit = negative_limit
    
    def compute_acceleration(self, vitesse : float, Te):
        error = self.target - vitesse

        P = self.kp * error

        self.integral += error * Te

        # saturation de l'intégrale
        self.integral = np.clip(self.integral, self.negative_limit, self.positive_limit)

        I = self.ki * self.integral

        u = P + I
        print("------------------")
        print("error : ", error)
        print("target : ", self.target)
        print("P : ", P)
        print("I : ", I)
        print("u : ", u)

        return u
    
    def set_gains(self, Kp : float, Ki : float):
        self.kp = Kp
        self.ki = Ki

    def set_target(self, target : float):
        self.target = target
