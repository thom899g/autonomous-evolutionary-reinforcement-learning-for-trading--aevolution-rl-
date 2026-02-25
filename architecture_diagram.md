# AEvolution-RL System Architecture

## Core Components
1. **EvolutionManager** - Orchestrates neural network evolution cycles
2. **RLAgentFactory** - Creates and manages RL trading agents
3. **MarketDataStream** - Real-time market data ingestion
4. **TradingEnvironment** - Gym-compatible trading simulation
5. **PerformanceAnalytics** - Metrics collection and analysis
6. **FirebaseStateManager** - Distributed state persistence

## Data Flow
Market Data → Stream Processor → Trading Environment → RL Agents → 
Evolution Manager → Updated Models → Firebase → Performance Dashboard

## Evolution Cycle
1. Initialize population of neural architectures
2. Evaluate fitness via trading performance
3. Select top performers via tournament selection
4. Apply mutation/crossover operations
5. Deploy new generation
6. Log all metrics to Firebase