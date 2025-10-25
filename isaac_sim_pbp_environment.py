"""
Isaac Sim Environment for Particle Belief Propagation Control
Implements the scenario from Figure 2 of the PBP paper where:
- Controlled object moves left to right at constant velocity
- Vertical acceleration is controlled
- Green circle denotes the target
- Applies design by contract principle
- Provides RL algorithm integration capability
"""

import sys
import os
# Add current directory to path FIRST to ensure local modules are imported correctly
# This MUST happen before Isaac Sim initialization
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from typing import Protocol, Optional, Tuple, Dict, Any
from abc import ABC, abstractmethod

# Import SimulatorInterface BEFORE Isaac Sim initialization
from simulator_interface import SimulatorInterface

# Updated imports for current Isaac Sim
from isaacsim import SimulationApp

# Initialize simulation app
simulation_app = SimulationApp({
    "headless": False,
    #"physics_gpu": 0,
    #"enable_gpu_pipeline": True
})

import omni.usd
from omni.isaac.core.world import World
from omni.isaac.core.objects import DynamicSphere
from omni.isaac.core.prims import GeometryPrim, XFormPrim
from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core.utils.prims import create_prim
from omni.isaac.core.materials import PreviewSurface
from pxr import UsdGeom, Gf, UsdPhysics, UsdLux, Sdf, PhysxSchema


class ControlAction(Protocol):
    """Contract for control actions in the environment"""
    vertical_acceleration: float

    def validate(self) -> bool:
        """Validate that the control action is within acceptable bounds"""
        return -10.0 <= self.vertical_acceleration <= 10.0


class EnvironmentState(Protocol):
    """Contract for environment state representation"""
    position: Tuple[float, float]  # (x, y) position
    velocity: Tuple[float, float]  # (vx, vy) velocity
    target_position: Tuple[float, float]  # target (x, y)
    time: float

    def distance_to_target(self) -> float:
        """Calculate distance to target"""
        return np.sqrt((self.position[0] - self.target_position[0])**2 +
                      (self.position[1] - self.target_position[1])**2)


class RLAlgorithm(ABC):
    """Abstract base class for RL algorithms - Design by Contract"""

    @abstractmethod
    def select_action(self, state: EnvironmentState) -> ControlAction:
        """
        Select action based on current state

        Preconditions:
        - state must be valid EnvironmentState

        Postconditions:
        - returned action must satisfy ControlAction.validate()
        """
        pass

    @abstractmethod
    def update(self, state: EnvironmentState, action: ControlAction,
               reward: float, next_state: EnvironmentState) -> None:
        """
        Update algorithm with experience

        Preconditions:
        - All parameters must be valid according to their contracts
        """
        pass


class SimpleControlAction:
    """Implementation of ControlAction contract"""

    def __init__(self, vertical_acceleration: float):
        self.vertical_acceleration = vertical_acceleration
        assert self.validate(), f"Invalid acceleration: {vertical_acceleration}"

    def validate(self) -> bool:
        return -10.0 <= self.vertical_acceleration <= 10.0


class SimpleEnvironmentState:
    """Implementation of EnvironmentState contract"""

    def __init__(self, position: Tuple[float, float], velocity: Tuple[float, float],
                 target_position: Tuple[float, float], time: float):
        self.position = position
        self.velocity = velocity
        self.target_position = target_position
        self.time = time

    def distance_to_target(self) -> float:
        return np.sqrt((self.position[0] - self.target_position[0])**2 +
                      (self.position[1] - self.target_position[1])**2)


class RandomRLAlgorithm(RLAlgorithm):
    """Example RL algorithm implementation for testing"""

    def __init__(self):
        self.action_history = []

    def select_action(self, state: EnvironmentState) -> ControlAction:
        # Simple strategy: move towards target vertically
        target_y = state.target_position[1]
        current_y = state.position[1]

        if target_y > current_y:
            acceleration = min(2.0, (target_y - current_y) * 0.5)
        else:
            acceleration = max(-2.0, (target_y - current_y) * 0.5)

        action = SimpleControlAction(acceleration)
        assert action.validate(), "Generated invalid action"
        return action

    def update(self, state: EnvironmentState, action: ControlAction,
               reward: float, next_state: EnvironmentState) -> None:
        self.action_history.append((state, action, reward, next_state))


class IsaacSimPBPEnvironment(SimulatorInterface):
    """
    Isaac Sim environment implementing the PBP control scenario
    Follows design by contract principles
    Implements SimulatorInterface for C-PBP compatibility
    """

    def __init__(
        self,
        horizontal_velocity: float = 1.0,
        target_position: Tuple[float, float] = (8.0, 0.0),
        target_radius: float = 0.5,
        obstacle_configs: Optional[list] = None,
        y_bounds: Tuple[float, float] = (-1.5, 1.5),
        actor_radius: float = 0.1,
        simulation_dt: float = 0.5,
        enable_physics_contacts: bool = False,
        remove_friction: bool = True
    ):
        """
        Initialize the environment (aligned with TrajectoryPlanningEnv)

        Args:
            horizontal_velocity: Constant horizontal velocity of controlled object (1.0 unit/step)
            target_position: (x, y) position of target (default: (8.0, 0.0))
            target_radius: Radius of target zone (default: 0.5)
            obstacle_configs: List of obstacle dicts with 'position' (x,y), 'radius', and 'color' (optional)
                            Example: [{'position': (3.0, 1.5), 'radius': 0.2, 'color': (0.9, 0.4, 0.2)}]
            y_bounds: Tuple of (min_y, max_y) bounds (default: (-1.5, 1.5))
            actor_radius: Radius of actor circle (default: 0.1)
            simulation_dt: Simulation timestep (default: 1.0 to match TrajectoryPlanningEnv)
            enable_physics_contacts: Enable physics contacts for simulation (default: True)
            remove_friction: Remove friction from physics materials (default: True)

        Preconditions:
        - horizontal_velocity > 0
        - simulation_dt > 0
        - All obstacles must be between starting point (x=0) and target x position
        """
        assert horizontal_velocity > 0, "Horizontal velocity must be positive"
        assert simulation_dt > 0, "Simulation dt must be positive"

        self.horizontal_velocity = horizontal_velocity
        self.target_position = target_position
        self.target_radius = target_radius
        self.y_bounds = y_bounds
        self.actor_radius = actor_radius
        self.simulation_dt = simulation_dt
        self.enable_physics_contacts = enable_physics_contacts
        self.remove_friction = remove_friction

        # Default obstacle configuration if none provided (matching TrajectoryPlanningEnv)
        if obstacle_configs is None:
            # Place obstacles between start (x=0) and target (x=8)
            self.obstacle_configs = [
                {'position': (2.0, 0.8), 'radius': 0.7},
                {'position': (4.0, -0.3), 'radius': 0.8},
                {'position': (6.0, 0.7), 'radius': 0.6}
            ]
        else:
            self.obstacle_configs = obstacle_configs
            # Validate obstacles are between start and target
            for obs in self.obstacle_configs:
                obs_x = obs['position'][0]
                assert 0 < obs_x < target_position[0], \
                    f"Obstacle at x={obs_x} must be between start (0) and target ({target_position[0]})"

        # Environment bounds (aligned with TrajectoryPlanningEnv)
        self.bounds = {
            'x_min': -1.0, 'x_max': target_position[0] + 1.0,
            'y_min': y_bounds[0], 'y_max': y_bounds[1]
        }

        # Create world
        self.world = World()
        """
        physics_context = getattr(self.world, "physics_context", None)
        if physics_context is None and hasattr(self.world, "get_physics_context"):
            physics_context = self.world.get_physics_context()
        if physics_context is not None:
            physics_context.enable_gpu_dynamics(True)
            physics_context.set_broadphase_type("GPU")
            print("✓ GPU dynamics enabled for Isaac Sim environment")
        """
        # Environment state
        self.current_state: Optional[EnvironmentState] = None
        self.controlled_object: Optional[DynamicSphere] = None
        self.target_object: Optional[DynamicSphere] = None
        self.obstacles = []

        # Create scene
        self._create_scene()

        # State dimensions
        self.state_dim = 4  # [x, y, vx, vy]
        self.control_dim = 1  # [ay] (vertical acceleration)

        # Planning mode: use simulation or formula
        # For realistic demo, we use simulation-based planning
        self.use_simulation_for_planning = True  # Set to False to use analytical formula

        # Physics simulation rate (typically 60 Hz in Isaac Sim)
        self.physics_dt = 1.0 / 60.0  # Isaac Sim default physics timestep

        # Number of physics steps per planning step
        # This ensures control is applied for the full simulation_dt duration
        self.num_physics_steps_per_planning_step = max(1, int(self.simulation_dt / self.physics_dt))

        # State cache for simulation-based planning
        self._state_cache = {}
        self._cache_enabled = False

        # Invariants
        self._check_invariants()

    # ========================================================================
    # SimulatorInterface Implementation for C-PBP Compatibility
    # ========================================================================

    def get_initial_state(self) -> np.ndarray:
        """
        Get the initial state of the system (aligned with TrajectoryPlanningEnv).

        Returns:
            Initial state vector [x, y, vx, vy] = [0, 0, 1, 0]
        """
        return np.array([0.0, 0.0, self.horizontal_velocity, 0.0])

    def get_state_dimension(self) -> int:
        """Get dimension of state vector."""
        return self.state_dim

    def get_control_dimension(self) -> int:
        """Get dimension of control vector."""
        return self.control_dim

    def step(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """
        Simulate one forward step.

        This can use either:
        1. Analytical formula (fast, for comparison with TrajectoryPlanningEnv)
        2. Isaac Sim physics simulation (realistic, for practical scenarios)

        The mode is controlled by self.use_simulation_for_planning.

        Args:
            state: Current state [x, y, vx, vy]
            control: Control input [ay] (y-acceleration)

        Returns:
            Next state [x', y', vx', vy']
        """
        if self.use_simulation_for_planning:
            return self._step_with_simulation(state, control)
        else:
            return self._step_with_formula(state, control)

    def _step_with_formula(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """
        Step using analytical formula (matching TrajectoryPlanningEnv).

        Fast but simplified dynamics.

        Args:
            state: Current state [x, y, vx, vy]
            control: Control input [ay]

        Returns:
            Next state [x', y', vx', vy']
        """
        x, y, vx, vy = state
        ay = np.clip(control[0], -1.0, 1.0)

        # Simple discrete dynamics
        vx_new = 1.0
        vy_new = vy + ay
        x_new = x + vx_new
        y_new = y + vy_new

        return np.array([x_new, y_new, vx_new, vy_new])

    def _step_with_simulation(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """
        Step using Isaac Sim physics simulation.

        This demonstrates realistic planning where the dynamics model is unknown
        and we must rely on simulation. This is the practical use case for C-PBP.

        The control is applied for multiple physics steps to match simulation_dt.
        For example, if simulation_dt=1.0 and physics runs at 60Hz (dt=1/60),
        then we run 60 physics steps with the control held constant.

        Note: This is slower than analytical formula but much more realistic.

        Args:
            state: Current state [x, y, vx, vy]
            control: Control input [ay]

        Returns:
            Next state [x', y', vx', vy'] from simulation
        """
        # Check cache first
        if self._cache_enabled:
            cache_key = (tuple(state), tuple(control))
            if cache_key in self._state_cache:
                return self._state_cache[cache_key].copy()

        # Save current object state
        original_pos = None
        original_vel = None
        if self.controlled_object:
            original_pos = self.controlled_object.get_world_pose()[0].copy()
            original_vel = self.controlled_object.get_linear_velocity().copy()

        # Set state
        x, y, vx, vy = state
        self.controlled_object.set_world_pose(position=np.array([x, y, 0.0]))
        self.controlled_object.set_linear_velocity(np.array([vx, vy, 0.0]))
        self.controlled_object.set_angular_velocity(np.array([0.0, 0.0, 0.0]))

        # Apply control for multiple physics steps to match simulation_dt
        ay = np.clip(control[0], -1.0, 1.0)
        current_velocity = self.controlled_object.get_linear_velocity()
        new_velocity = np.array([
                1,  # Constant horizontal velocity
                current_velocity[1] + ay * self.simulation_dt,  # Integrate acceleration
                0.0
        ])
        self.controlled_object.set_linear_velocity(new_velocity)
        for _ in range(self.num_physics_steps_per_planning_step):
            # Step simulation WITHOUT rendering (faster)
            self.controlled_object.set_linear_velocity(new_velocity)
            self.world.step(render=False)

        # Get resulting state after all physics steps
        position = self.controlled_object.get_world_pose()[0]
        velocity = self.controlled_object.get_linear_velocity()
        next_state = np.array([
            float(position[0]),
            float(position[1]),
            float(velocity[0]),
            float(velocity[1])
        ])

        # Restore original state (so planning doesn't affect actual environment)
        if original_pos is not None:
            self.controlled_object.set_world_pose(position=original_pos)
            self.controlled_object.set_linear_velocity(original_vel)
            self.controlled_object.set_angular_velocity(np.array([0.0, 0.0, 0.0]))

        # Cache result
        if self._cache_enabled:
            self._state_cache[cache_key] = next_state.copy()

        return next_state

    def compute_cost(self, state: np.ndarray, control: np.ndarray) -> Tuple[float, float]:
        """
        Evaluate cost function for given state and control (aligned with TrajectoryPlanningEnv).

        State costs:
        - Collision with obstacles or out of bounds: 100.0
        - Distance to target: proportional
        - Y centering: small penalty for |y|

        Control costs:
        - Quadratic penalty on control magnitude

        Args:
            state: State [x, y, vx, vy]
            control: Control [ay]

        Returns:
            Tuple of (state_cost, control_cost)
        """
        x, y, vx, vy = state

        # Cost weights (matching TrajectoryPlanningEnv)
        cost_weights = {
            "collision": 1000.0,
            "target_distance": 5.0,
            "y_centering": 1.0,
            "control": 0.1
        }

        # Collision cost (includes boundaries)
        collision_cost = 0.0
        if self._check_collision(state):
            collision_cost = cost_weights["collision"]

        # Target distance cost - focus on y when near/at target x
        if x >= 7.0:  # Near target x
            # Focus on reaching target y position
            y_error = (y - self.target_position[1]) ** 2
            target_cost = cost_weights["target_distance"] * 5.0 * y_error
        else:
            # General distance to target
            target_dist = np.linalg.norm(state[:2] - np.array(self.target_position))
            target_cost = cost_weights["target_distance"] * target_dist
        target_cost = 0
        # Y centering cost - encourage staying near y=0 (or target_y) throughout
        centering_cost = cost_weights["y_centering"] * (y ** 2)
        centering_cost = 0.0
        # Velocity penalty - discourage large y velocities
        velocity_cost = 0.5 * (vy ** 2)
        velocity_cost = 0.0
        success_cost = 0.0
        if self.check_success(state):
            success_cost = -500.0  # Reward for success

        # Total state cost
        state_cost = collision_cost + target_cost + centering_cost + velocity_cost + success_cost - 40.0

        # Control cost
        control_cost = cost_weights["control"] * (control[0] ** 2)

        return state_cost, control_cost

    def is_terminal(self, state: np.ndarray) -> bool:
        """
        Check if state is terminal.

        Args:
            state: State vector [x, y, vx, vy]

        Returns:
            True if episode should end
        """
        x, y, vx, vy = state

        # Reached target x position
        if x >= self.target_position[0]:
            return True

        # Collision
        if self._check_collision(state):
            return True

        # Out of bounds
        if y < self.bounds['y_min'] or y > self.bounds['y_max']:
            return True

        return False

    def check_success(self, state: np.ndarray) -> bool:
        """
        Check if agent successfully reached target (aligned with TrajectoryPlanningEnv).

        Args:
            state: State vector [x, y, vx, vy]

        Returns:
            True if in target zone
        """
        x, y, vx, vy = state

        if x >= self.target_position[0]:
            # Check if within target radius in y direction
            y_dist = abs(y - self.target_position[1])
            return y_dist <= self.target_radius

        return False

    def enable_cache(self):
        """Enable state transition caching for faster planning."""
        self._cache_enabled = True
        print(f"State cache enabled. Cache will store simulation results.")

    def disable_cache(self):
        """Disable state transition caching."""
        self._cache_enabled = False
        print(f"State cache disabled.")

    def clear_cache(self):
        """Clear the state transition cache."""
        cache_size = len(self._state_cache)
        self._state_cache.clear()
        print(f"Cache cleared ({cache_size} entries removed).")

    def get_cache_stats(self):
        """Get statistics about the state cache."""
        return {
            'enabled': self._cache_enabled,
            'size': len(self._state_cache),
            'planning_mode': 'simulation' if self.use_simulation_for_planning else 'formula'
        }

    def set_planning_mode(self, use_simulation: bool):
        """
        Set whether to use simulation or formula for planning.

        Args:
            use_simulation: If True, use Isaac Sim physics. If False, use analytical formula.
        """
        self.use_simulation_for_planning = use_simulation
        mode = "simulation-based (realistic)" if use_simulation else "formula-based (fast)"
        print(f"Planning mode set to: {mode}")
        # Clear cache when changing modes
        if len(self._state_cache) > 0:
            self.clear_cache()

    def print_timestep_info(self):
        """Print information about timestep configuration."""
        print(f"\n{'='*70}")
        print("Timestep Configuration:")
        print(f"  Planning timestep (simulation_dt): {self.simulation_dt:.4f} s")
        print(f"  Physics timestep (physics_dt): {self.physics_dt:.6f} s")
        print(f"  Physics steps per planning step: {self.num_physics_steps_per_planning_step}")
        print(f"  Physics rate: {1.0/self.physics_dt:.1f} Hz")
        print(f"\nControl Application:")
        print(f"  Each control is applied for {self.num_physics_steps_per_planning_step} physics steps")
        print(f"  Total duration per control: {self.num_physics_steps_per_planning_step * self.physics_dt:.4f} s")
        print(f"  ≈ simulation_dt: {self.simulation_dt:.4f} s")
        print(f"\nAlignment:")
        print(f"  Planning and execution are ALIGNED")
        print(f"  Both use {self.num_physics_steps_per_planning_step} physics steps per discrete step")
        print(f"{'='*70}\n")

    def set_camera_view(self):
        """Manually set the camera to top-down view."""
        import omni.kit.viewport.utility as vp_util

        camera_path = "/World/Camera"

        try:
            viewport = vp_util.get_active_viewport()
            if viewport:
                viewport.set_active_camera(camera_path)
                print(f"✓ Camera view set to: {camera_path}")
                print(f"  Top-down view active!")
                return True
            else:
                print("✗ Could not get active viewport")
                return False
        except Exception as e:
            print(f"✗ Could not set camera view: {e}")
            print(f"\nManual steps:")
            print(f"  1. In Isaac Sim, click on the Viewport")
            print(f"  2. Go to: Viewport menu -> Camera")
            print(f"  3. Select: {camera_path}")
            print(f"  4. You should see a top-down view of the scene")
            return False

    # ========================================================================
    # Environment-specific Methods (for Isaac Sim execution)
    # ========================================================================

    def _create_scene(self):
        """Create the simulation scene with controlled object, target, and obstacles"""
        # Add lighting to the scene
        stage = omni.usd.get_context().get_stage()

        # Create a distant light (like sunlight)
        distant_light = UsdLux.DistantLight.Define(stage, "/World/DistantLight")
        distant_light.CreateIntensityAttr(1000)
        distant_light.AddOrientOp().Set(Gf.Quatf(0.5, 0.5, 0.5, 0.5))

        # Create a dome light for ambient lighting
        dome_light = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        dome_light.CreateIntensityAttr(500)

        # Add a ground plane for visual reference
        from omni.isaac.core.objects import GroundPlane
        ground_plane = GroundPlane(
            prim_path="/World/GroundPlane",
            size=20.0,
            color=np.array([0.2, 0.2, 0.25])  # Dark blue-gray
        )
        self.world.scene.add(ground_plane)

        # Create controlled object (bright blue sphere)
        self.controlled_object = DynamicSphere(
            prim_path="/World/controlled_object",
            name="controlled_object",
            position=np.array([0.0, 1.0, 0.0]),
            radius=0.1,
            color=np.array([0.2, 0.5, 1.0])  # Bright cyan-blue
        )
        if self.remove_friction:
            self._apply_zero_friction(self.controlled_object.prim)

        # Create target (bright green sphere) - KINEMATIC
        self.target_object = DynamicSphere(
            prim_path="/World/target",
            name="target",
            position=np.array([self.target_position[0], self.target_position[1], 0.0]),
            radius=0.15,
            color=np.array([0.2, 1.0, 0.2])
        )
        if not self.enable_physics_contacts:
            self._disable_contacts_for_prim(self.target_object.prim)
        if self.remove_friction:
            self._apply_zero_friction(self.target_object.prim)

        # Create obstacles from configuration - KINEMATIC
        # All obstacles are placed between start (x=0) and target
        for i, obs_config in enumerate(self.obstacle_configs):
            pos = obs_config['position']
            radius = obs_config.get('radius', 0.2)
            color = obs_config.get('color', (0.9, 0.4, 0.2))  # Default orange-red

            obstacle = DynamicSphere(
                prim_path=f"/World/obstacle_{i}",
                name=f"obstacle_{i}",
                position=np.array([pos[0], pos[1], 0.0]),
                radius=radius,
                color=np.array(color)
            )
            if not self.enable_physics_contacts:
                self._disable_contacts_for_prim(obstacle.prim)
            if self.remove_friction:
                self._apply_zero_friction(obstacle.prim)

            self.obstacles.append(obstacle)

        # Add to world
        self.world.scene.add(self.controlled_object)
        self.world.scene.add(self.target_object)
        for obstacle in self.obstacles:
            self.world.scene.add(obstacle)

        # Set up camera for top-down view
        self._setup_camera()

        # Initialize the world after adding all objects
        self.world.reset()

    def _setup_camera(self):
        """Set up camera with a top-down view of the scene"""
        from omni.isaac.core.utils.stage import get_current_stage
        import omni.kit.viewport.utility as vp_util

        stage = get_current_stage()

        # Create or get the camera
        camera_path = "/World/Camera"

        # Create camera prim if it doesn't exist
        if not stage.GetPrimAtPath(camera_path):
            camera = UsdGeom.Camera.Define(stage, camera_path)
        else:
            camera = UsdGeom.Camera.Get(stage, camera_path)

        # Isaac Sim coordinate system: X-right, Y-forward, Z-up
        # Scene spans: x=0 to x=8, y=-1.5 to y=1.5, z=0 (ground)
        # Camera position: directly above the center, looking down

        center_x = self.target_position[0] / 2.0  # Center of trajectory (x=4)
        center_y = (self.y_bounds[0] + self.y_bounds[1]) / 2.0  # Center of y bounds (y=0)
        camera_height = 15.0  # Height above ground (Z-up)

        # Position camera above the scene center
        camera_position = Gf.Vec3d(center_x, center_y, camera_height)

        # Get camera transform
        xform = camera.GetPrim()
        xform_api = UsdGeom.XformCommonAPI(xform)

        # Set position
        xform_api.SetTranslate(camera_position)

        # Rotate camera to look straight down
        # In Isaac Sim (Z-up), looking down means rotating around X axis by -90 degrees
        # This makes the camera point along -Z axis (down)
        xform_api.SetRotate((-90, 0, 0), UsdGeom.XformCommonAPI.RotationOrderXYZ)

        # Set scale (default)
        xform_api.SetScale((1.0, 1.0, 1.0))
        if False:
            # Try to set this as the active viewport camera
            try:
                viewport = vp_util.get_active_viewport()
                if viewport:
                    viewport.set_active_camera(camera_path)
                    print(f"Camera set to: {camera_path}")
            except Exception as e:
                print(f"Could not set active camera (you may need to select it manually): {e}")
                print(f"Camera created at: {camera_path}")
                print(f"To use: In Isaac Sim, go to Viewport -> Camera -> {camera_path}")

    def reset(self) -> np.ndarray:
        """
        Reset environment to initial state (C-PBP compatible, aligned with TrajectoryPlanningEnv).

        Postconditions:
        - Returns valid state vector
        - Object is at starting position [0, 0, 0]

        Returns:
            Initial state vector [x, y, vx, vy] = [0, 0, 1, 0]
        """
        # Reset controlled object position and velocity only
        # Don't reset kinematic objects (target and obstacles)
        initial_position = np.array([0.0, 0.0, 0.0])  # Changed from (0, 1, 0) to (0, 0, 0)
        initial_velocity = np.array([self.horizontal_velocity, 0.0, 0.0])

        if self.controlled_object:
            self.controlled_object.set_world_pose(position=initial_position)
            self.controlled_object.set_linear_velocity(initial_velocity)
            # Set angular velocity to zero
            self.controlled_object.set_angular_velocity(np.array([0.0, 0.0, 0.0]))

        # Create initial state (for backwards compatibility with RL interface)
        self.current_state = SimpleEnvironmentState(
            position=(0.0, 0.0),  # Changed from (0, 1) to (0, 0)
            velocity=(self.horizontal_velocity, 0.0),
            target_position=self.target_position,
            time=0.0
        )

        self._check_invariants()
        return self.get_initial_state()

    def step_env(self, action: ControlAction) -> Tuple[EnvironmentState, float, bool]:
        """
        Execute one simulation step with given action (for RL interface).

        Preconditions:
        - action must satisfy ControlAction contract
        - Environment must be initialized

        Postconditions:
        - Returns valid EnvironmentState, reward, and done flag
        """
        assert action.validate(), "Invalid action provided"
        assert self.current_state is not None, "Environment not initialized"

        # Apply vertical acceleration while maintaining horizontal velocity
        if self.controlled_object:
            current_velocity = self.controlled_object.get_linear_velocity()
            new_velocity = np.array([
                self.horizontal_velocity,  # Constant horizontal velocity
                current_velocity[1] + action.vertical_acceleration * self.simulation_dt,
                0.0
            ])
            self.controlled_object.set_linear_velocity(new_velocity)

        # Step simulation
        self.world.step(render=True)

        # Update state
        if self.controlled_object:
            position = self.controlled_object.get_world_pose()[0]
            velocity = self.controlled_object.get_linear_velocity()

            self.current_state = SimpleEnvironmentState(
                position=(float(position[0]), float(position[1])),
                velocity=(float(velocity[0]), float(velocity[1])),
                target_position=self.target_position,
                time=self.current_state.time + self.simulation_dt
            )

        # Calculate reward and done condition
        reward = self._calculate_reward(action)
        done = self._is_done()

        self._check_invariants()
        return self.current_state, reward, done

    def step_and_render(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """
        Execute one step in the Isaac Sim environment with rendering.

        This method applies the control to the actual Isaac Sim environment
        and updates the visualization. Use this for executing planned trajectories.

        The control is applied for multiple physics steps to match simulation_dt,
        ensuring alignment between planning and execution.

        Args:
            state: Current state [x, y, vx, vy] (for reference)
            control: Control input [ay] (y-acceleration, clipped to [-1, 1])

        Returns:
            Next state [x', y', vx', vy'] from actual simulation
        """
        if not self.controlled_object:
            return state  # Fallback if no object

        # Apply control for multiple physics steps to match simulation_dt
        ay = np.clip(control[0], -1.0, 1.0)

        for step_idx in range(self.num_physics_steps_per_planning_step):
            # Maintain constant horizontal velocity and apply vertical acceleration
            current_velocity = self.controlled_object.get_linear_velocity()
            new_velocity = np.array([
                self.horizontal_velocity,  # Constant horizontal velocity
                current_velocity[1] + ay * self.physics_dt,  # Integrate acceleration
                0.0
            ])
            self.controlled_object.set_linear_velocity(new_velocity)

            # Step simulation with rendering (only render on last step for performance)
            render = (step_idx == self.num_physics_steps_per_planning_step - 1)
            self.world.step(render=render)

        # Get actual state from simulation after all physics steps
        position = self.controlled_object.get_world_pose()[0]
        velocity = self.controlled_object.get_linear_velocity()

        return np.array([
            float(position[0]),
            float(position[1]),
            float(velocity[0]),
            float(velocity[1])
        ])

    def _calculate_reward(self, action: ControlAction) -> float:
        """Calculate reward based on current state and action"""
        if self.current_state is None:
            return 0.0

        # Distance to target (negative reward for being far)
        distance_penalty = -self.current_state.distance_to_target()

        # Control effort penalty
        control_penalty = -0.1 * abs(action.vertical_acceleration)

        # Collision penalty (simplified - check if too close to obstacles)
        collision_penalty = 0.0
        current_pos = self.current_state.position
        for obstacle in self.obstacles:
            if obstacle.get_world_pose() is not None:
                obs_pos = obstacle.get_world_pose()[0]
                dist_to_obs = np.sqrt((current_pos[0] - obs_pos[0])**2 +
                                    (current_pos[1] - obs_pos[1])**2)
                if dist_to_obs < 0.4:  # Close to obstacle
                    collision_penalty -= 10.0

        # Boundary penalty
        boundary_penalty = 0.0
        if (current_pos[0] < self.bounds['x_min'] or current_pos[0] > self.bounds['x_max'] or
            current_pos[1] < self.bounds['y_min'] or current_pos[1] > self.bounds['y_max']):
            boundary_penalty = -50.0

        return distance_penalty + control_penalty + collision_penalty + boundary_penalty

    def _is_done(self) -> bool:
        """
        Check if episode is complete

        Episode terminates when:
        1. Controlled sphere reaches the same x position as target
        2. Object goes out of bounds
        3. Time limit exceeded
        """
        if self.current_state is None:
            return True

        pos = self.current_state.position
        target_x = self.target_position[0]

        # Episode done if controlled object reaches target x position
        # (moved to the right far enough)
        if pos[0] >= target_x:
            return True

        # Episode done if out of bounds
        if (pos[0] < self.bounds['x_min'] or pos[0] > self.bounds['x_max'] or
            pos[1] < self.bounds['y_min'] or pos[1] > self.bounds['y_max']):
            return True

        # Episode done if time limit exceeded
        if self.current_state.time > 20.0:
            return True

        return False

    def _check_collision(self, state: np.ndarray) -> bool:
        """
        Check if actor collides with any obstacle or goes out of bounds (aligned with TrajectoryPlanningEnv).

        Args:
            state: State [x, y, vx, vy] as numpy array

        Returns:
            True if collision detected or out of bounds
        """
        x, y = state[:2]

        # Check boundary collision
        if y < self.bounds['y_min'] or y > self.bounds['y_max']:
            return True

        # Check obstacle collision
        actor_pos = state[:2]

        # Convert obstacle configs to numpy for comparison
        for obs_config in self.obstacle_configs:
            obs_pos = np.array(obs_config['position'])
            obs_radius = obs_config.get('radius', 0.2)
            distance = np.linalg.norm(actor_pos - obs_pos)

            if distance < (self.actor_radius + obs_radius):
                return True

        return False

    def _check_invariants(self):
        """Check class invariants - Design by Contract"""
        assert self.horizontal_velocity > 0, "Horizontal velocity invariant violated"
        assert self.simulation_dt > 0, "Simulation dt invariant violated"
        if self.current_state:
            assert isinstance(self.current_state.position, tuple), "State position must be tuple"
            assert len(self.current_state.position) == 2, "Position must be 2D"

    def get_state(self) -> Optional[EnvironmentState]:
        """Get current environment state"""
        return self.current_state

    def run_with_rl_algorithm(self, rl_algorithm: RLAlgorithm, episodes: int = 10):
        """
        Run environment with provided RL algorithm

        Preconditions:
        - rl_algorithm must implement RLAlgorithm contract
        - episodes > 0
        """
        assert episodes > 0, "Number of episodes must be positive"

        for episode in range(episodes):
            print(f"Episode {episode + 1}/{episodes}")
            state = self.reset()
            total_reward = 0.0
            step_count = 0

            while True:
                # Get action from RL algorithm
                action = rl_algorithm.select_action(state)
                assert action.validate(), "RL algorithm produced invalid action"

                # Execute step
                next_state, reward, done = self.step_env(action)
                total_reward += reward
                step_count += 1

                # Update RL algorithm
                rl_algorithm.update(state, action, reward, next_state)

                state = next_state

                if done:
                    break

            print(f"Episode {episode + 1} completed: {step_count} steps, "
                  f"total reward: {total_reward:.2f}, "
                  f"final distance to target: {state.distance_to_target():.2f}")

    def close(self):
        """Clean up resources"""
        if hasattr(self, 'world'):
            self.world.stop()
        simulation_app.close()

    def _disable_contacts_for_prim(self, prim):
        """Disable collision response and gravity on the given prim."""
        collision_api = UsdPhysics.CollisionAPI.Apply(prim)
        if collision_api:
            attr = collision_api.GetCollisionEnabledAttr()
            if attr:
                attr.Set(False)

        rb_api = UsdPhysics.RigidBodyAPI.Apply(prim)
        if rb_api and hasattr(rb_api, "GetDisableGravityAttr"):
            disable_attr = rb_api.GetDisableGravityAttr()
            if disable_attr:
                disable_attr.Set(True)
        else:
            custom_attr = prim.GetAttribute("physics:disableGravity")
            if not custom_attr:
                custom_attr = prim.CreateAttribute("physics:disableGravity", Sdf.ValueTypeNames.Bool)
            custom_attr.Set(True)

    def _apply_zero_friction(self, prim):
        """Force zero static and dynamic friction on the given prim."""
        material_api = PhysxSchema.PhysxMaterialAPI.Apply(prim)
        if material_api:
            if hasattr(material_api, "CreateStaticFrictionAttr"):
                material_api.CreateStaticFrictionAttr(0.0)
            if hasattr(material_api, "CreateDynamicFrictionAttr"):
                material_api.CreateDynamicFrictionAttr(0.0)
            if hasattr(material_api, "CreateRestitutionAttr"):
                material_api.CreateRestitutionAttr(0.0)


def main():
    """Example usage of the environment (aligned with TrajectoryPlanningEnv)"""
    print("Creating Isaac Sim PBP Environment...")
    print("(Aligned with TrajectoryPlanningEnv default configuration)")

    # Create environment with default configuration (matching TrajectoryPlanningEnv)
    # Default obstacles at x=[2.0, 4.0, 6.0], target at x=8.0, y=0.0
    env = IsaacSimPBPEnvironment()

    print(f"\nEnvironment Configuration:")
    print(f"  Obstacles: {len(env.obstacle_configs)}")
    for i, obs in enumerate(env.obstacle_configs):
        print(f"    Obstacle {i+1}: center={obs['position']}, radius={obs['radius']}")
    print(f"  Target position: {env.target_position}")
    print(f"  Target radius: {env.target_radius}")
    print(f"  Y bounds: {env.y_bounds}")
    print(f"  Actor radius: {env.actor_radius}")
    print(f"  Initial state: {env.get_initial_state()}")
    print(f"  Episode terminates when controlled object reaches x >= {env.target_position[0]}")

    # Create RL algorithm
    rl_algo = RandomRLAlgorithm()

    try:
        print("Running environment with RL algorithm...")
        env.run_with_rl_algorithm(rl_algo, episodes=3)

        print("\nManual control example...")
        state = env.reset()

        for step in range(100):
            # Simple manual control - move towards target
            target_y = state.target_position[1]
            current_y = state.position[1]

            if target_y > current_y:
                acceleration = 1.0
            else:
                acceleration = -1.0

            action = SimpleControlAction(acceleration)
            state, reward, done = env.step_env(action)

            if step % 10 == 0:
                print(f"Step {step}: Position {state.position}, "
                      f"Distance to target: {state.distance_to_target():.2f}")

            if done:
                print(f"Episode completed at step {step}")
                break

    finally:
        env.close()


if __name__ == "__main__":
    main()