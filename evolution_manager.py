"""
AEvolution-RL Evolution Manager
Core component for autonomous neural architecture evolution
Implements tournament selection, mutation strategies, and generation management
"""
import logging
import random
import time
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from datetime import datetime
import hashlib

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class EvolutionStatus(Enum):
    INITIALIZED = "initialized"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ERROR = "error"

@dataclass
class NetworkArchitecture:
    """Represents a neural network architecture for trading strategies"""
    id: str
    layers: List[int]  # Number of neurons per layer
    activation_functions: List[str]
    connections: Dict[Tuple[int, int], float]  # Connection weights between neurons
    performance_metrics: Dict[str, float] = field(default_factory=dict)
    generation: int = 0
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    mutation_history: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        """Initialize architecture with validation"""
        if not self.id:
            self.id = hashlib.md5(str(time.time()).encode()).hexdigest()[:12]
        if len(self.layers) != len(self.activation_functions):
            raise ValueError("Layers and activation functions must have same length")
    
    def to_firestore_dict(self) -> Dict[str, Any]:
        """Convert to Firestore-compatible dictionary"""
        return {
            'id': self.id,
            'layers': self.layers,
            'activation_functions': self.activation_functions,
            'connections': {f"{k[0]}_{k[1]}": v for k, v in self.connections.items()},
            'performance_metrics': self.performance_metrics,
            'generation': self.generation,
            'created_at': self.created_at,
            'mutation_history': self.mutation_history
        }
    
    @classmethod
    def from_firestore_dict(cls, data: Dict[str, Any]) -> 'NetworkArchitecture':
        """Create from Firestore dictionary"""
        # Reconstruct connections dictionary
        connections = {}
        for key, value in data.get('connections', {}).items():
            i, j = map(int, key.split('_'))
            connections[(i, j)] = value
        
        return cls(
            id=data.get('id', ''),
            layers=data.get('layers', []),
            activation_functions=data.get('activation_functions', []),
            connections=connections,
            performance_metrics=data.get('performance_metrics', {}),
            generation=data.get('generation', 0),
            created_at=data.get('created_at', datetime.utcnow().isoformat()),
            mutation_history=data.get('mutation_history', [])
        )

class EvolutionManager:
    """Manages autonomous evolution of neural network architectures"""
    
    def __init__(
        self,
        population_size: int = 50,
        mutation_rate: float = 0.3,
        crossover_rate: float = 0.4,
        tournament_size: int = 5,
        max_generations: int = 1000,
        firestore_client = None
    ):
        """
        Initialize evolution manager
        
        Args:
            population_size: Number of networks per generation
            mutation_rate: Probability of mutation
            crossover_rate: Probability of crossover
            tournament_size: Size for tournament selection
            max_generations: Maximum generations to evolve
            firestore_client: Firebase Firestore client for state persistence
        """
        self.population: List[NetworkArchitecture] = []
        self.population_size = max(10, population_size)  # Minimum 10 networks
        self.mutation_rate = min(max(0.01, mutation_rate), 0.5)  # Bound between 1% and 50%
        self.crossover_rate = min(max(0.1, crossover_rate), 0.8)
        self.tournament_size = max(3, tournament_size)
        self.max_generations = max_generations
        self.current_generation = 0
        self.status = EvolutionStatus.INITIALIZED
        self.best_network: Optional[NetworkArchitecture] = None
        self.performance_history: List[Dict[str, Any]] = []
        self.firestore_client = firestore_client
        
        logger.info(f"Evolution Manager initialized with population size: {self.population_size}")
    
    def initialize_population(self, input_size: int, output_size: int) -> None:
        """Initialize random population of neural architectures"""
        logger.info(f"Initializing population with input_size={input_size}, output_size={output_size}")
        self.population = []
        
        for i in range(self.population_size):
            # Random architecture generation
            num_layers = random.randint(2, 5)  # 2 to 5 hidden layers
            layers = []
            activation_functions = []
            
            # Input layer
            layers.append(input_size)
            activation_functions.append('relu