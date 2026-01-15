import rclpy
import numpy as np
import math
from command.PID_controller import PIDController
from rclpy.node import Node
from std_msgs.msg import Float32, Int32
from geometry_msgs.msg import Point
from can_zoe_interfaces.msg import Kinematics
from rcl_interfaces.msg import SetParametersResult
from custome_messages.msg import Test
# from custome_messages.msg import Test

TARGET_SPEED = 2.78


class Main_control(Node):
	def __init__(self):
		super().__init__('main_control_node')

		# subscribers
		self.IsWatching = self.create_subscription(Point, '/gaze/point', self.attention_callback, 10)
		self.NavLine = self.create_subscription(Float32, '/angle', self.lateral_callback, 10)
		self.kinematics = self.create_subscription(Kinematics, '/vehicle/kinematics', self.kinematics_callback, 10)
		self.emmergency_stop = self.creat_subscription(Int32, '/stop_nav', self.emmergency_stop_callback, 10)

		# publishers
		self.torque = self.create_publisher(Float32, '/mabx/torque_setpoint', 10)
		self.angle = self.create_publisher(Float32, '/mabx/steering_angle_setpoint', 10)
		self.variables = self.create_publisher(Test, '/variables', 10)

		# variables
		self.error = 0
		self.speed = 0
		#self.target = TARGET_SPEED
		self.last_time = 0
		self.stop = False

		# Paramètres pour sliders
		self.declare_parameter('Kp_accel', 1.0)
		self.declare_parameter('Ki_accel', 1.0)
		self.declare_parameter('Kp_brake', 0.5)
		self.declare_parameter('Ki_brake', 0.2)
		self.declare_parameter('Speed', TARGET_SPEED)

		# Callback pour suivi des changements de paramètres
		self.add_on_set_parameters_callback(self.param_callback)

		# PI controller
		#self.controller = PIDController(1, 1, self.target, 2.5, -2.5) #TODO regler les saturations et les gains
		
		self.controller = PIDController(1, 1, TARGET_SPEED, 2.5, -2.5)

	def param_callback(self, params):
		# changement des params par slider
		return SetParametersResult(successful=True)

	def acceleration_to_value(self, acceleration: float) -> float:
		if acceleration < 0:
			# Freinage
			torque = np.interp(acceleration, [-5.27, -0.1], [-1000.0, -400.0])
		else:
			# Accélération
			torque = np.interp(acceleration, [0.0, 5.27], [0.0, 50.0])
			
		return float(np.clip(torque, -1000.0, 50.0))
	
	def emmergency_stop_callback(self, msg):
		# arret d'urgence
		if(msg.data == 1):
			self.target = 0
			self.stop = True
		# pas d'arrêt d'urgence
		elif(msg.data == 0):
			self.stop = False
	
	def attention_callback(self, msg):
		if (msg.x == 0  & self.stop == False) :
			# attentif et pas d'arrêt d'urgence, la voiture avance
			self.target = TARGET_SPEED
		elif(msg.x == 1) :
			# pas attentif, on donne la consigne de s'arrêter
			self.target = 0
		self.controller.set_target(self.target)
		
	def kinematics_callback(self, msg):
		
		message = Float32()
		msg_var = Test()

		# recuperer le temps pour le calcul du PI
		if (self.last_time == 0):
			self.last_time = self.get_clock().now().nanoseconds

		current_time = self.get_clock().now().nanoseconds
		delta_time = (current_time - self.last_time) * 1e-9 # passer de nanosecondes en secondes 

		self.speed = msg.longitudinal_speed
		#self.error = self.target - self.speed
		self.error = self.get_parameter('Speed').value - self.speed

		msg_var.longitudinal_speed = self.speed
		msg_var.error = self.error
		msg_var.target_speed = self.get_parameter('Speed').value

		# implémenter le slider pour trouver les meilleures valeurs
		if (self.error >= 0):
			Kp = self.get_parameter('Kp_accel').value
			Ki = self.get_parameter('Ki_accel').value
		else:
			Kp = self.get_parameter('Kp_brake').value
			Ki = self.get_parameter('Ki_brake').value
		
		self.controller.set_target(self.get_parameter('Speed').value)
			
		self.controller.set_gains(Kp, Ki)

		"""if(self.error > 0):
			# on met les gains pour accélérer
			self.controller.set_gains(1, 1)

		elif (self.error <= 0):
			# les gains pour freiner
			self.controller.set_gains(0.5, 0.5)"""

		# calcul de l'accélération
		acceleration = self.controller.compute_acceleration(self.speed, delta_time)
		msg_var.acceleration = acceleration

		# convertir en valeur qui fait sens (entre -1000 et -400 ou 0 et 50)
		acceleration = self.acceleration_to_value(acceleration)
		msg_var.converted_acceleration = acceleration
		message.data = acceleration

		self.variables.publish(msg_var)

		self.torque.publish(message)

		self.last_time = current_time
		
	def lateral_callback(self, msg):
		# msg contient juste un float qui comprend l'angle désiré des roues en degrés
		calculated_angle = Float32()

		angle = msg.data # conversion de degrés en radians enlevée (faite dans tentacules)
		angle_volant = angle * 15 # trouver l'angle au volant

		# s'assurer que l'angle est dans le bon intervalle
		angle_volant = max(angle_volant, - 2.5 * np.pi)
		angle_volant = min(angle_volant, 2.5 * np.pi)

		calculated_angle.data = angle_volant 

		self.angle.publish(calculated_angle)
         
def main():
    rclpy.init()
    main_control = Main_control()
    try:
        rclpy.spin(main_control)
    except KeyboardInterrupt:
        pass
