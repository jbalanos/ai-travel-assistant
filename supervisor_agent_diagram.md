# Supervisor-Based Multi-Agent System Diagram

```mermaid
graph TB
    %% Supervisor System
    subgraph SupervisorSystem["Supervisor-Based Multi-Agent System"]
        direction TB
        
        subgraph Supervisor["Supervisor Agent (Coordinator)"]
            SupModel["GPT-4.1-mini Model"]
            SupPrompt["Supervisor Prompt"]
        end
        
        %% Individual Agents
        subgraph FlightAgent["Flight Assistant Agent"]
            FlightModel["GPT-4o Model"]
            FlightTools["Flight Tools"]
        end
        
        subgraph HotelAgent["Hotel Assistant Agent"]
            HotelModel["GPT-4o Model"]
            HotelTools["Hotel Tools"]
        end
        
        subgraph WeatherAgent["Weather Assistant Agent"]
            WeatherModel["GPT-4o Model"]
            WeatherTools["Weather Tools"]
        end
    end
    
    %% External Tools & Services
    subgraph ExternalServices["External Services"]
        AmadeusAPI["Amadeus API (Flights & Hotels)"]
        OpenMeteoAPI["Open-Meteo API (Weather)"]
        BookingsDB["Bookings Database (SQLite)"]
    end

    %% State Management
    subgraph StateManagement["State Management"]
        SqliteCheckpointer["SQLite Checkpointer"]
    end

    %% User interaction flow
    User["User"] --> SupervisorSystem
    
    %% Supervisor decision flow
    Supervisor --> FlightAgent
    Supervisor --> HotelAgent
    Supervisor --> WeatherAgent
    
    %% Agent execution paths
    SupModel --> SupPrompt
    FlightModel <--> FlightTools
    HotelModel <--> HotelTools
    WeatherModel <--> WeatherTools
    
    %% Tool connections to external services
    FlightTools --> AmadeusAPI
    FlightTools --> BookingsDB
    HotelTools --> AmadeusAPI
    HotelTools --> BookingsDB
    WeatherTools --> OpenMeteoAPI
    
    %% State connections
    SupervisorSystem --> SqliteCheckpointer
    
    %% Style definitions
    classDef agentClass fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    classDef nodeClass fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
    classDef serviceClass fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px
    classDef stateClass fill:#fff3e0,stroke:#e65100,stroke-width:2px
    
    class SupModel,FlightModel,HotelModel,WeatherModel nodeClass
    class Supervisor,FlightAgent,HotelAgent,WeatherAgent,SupervisorSystem agentClass
    class AmadeusAPI,OpenMeteoAPI,BookingsDB serviceClass
    class SqliteCheckpointer stateClass
```

