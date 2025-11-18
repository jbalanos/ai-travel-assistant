# Swarm-Based Multi-Agent System Diagram

```mermaid
graph TB
    %% Swarm System
    subgraph SwarmSystem["Swarm-Based Multi-Agent System"]
        direction TB
        
        subgraph SwarmCoordinator["Swarm Coordinator (langgraph-swarm)"]
            Swarm["Swarm Entry Point"]
        end
        
        %% Individual Agents
        subgraph FlightAgent["Flight Assistant Agent"]
            direction TB
            FlightModel["GPT-4.1-mini Model"]
            FlightTools["Flight Tools (Search, Price, Book)"]
            FlightState["Flight State Management"]
        end
        
        subgraph HotelAgent["Hotel Assistant Agent"]
            direction TB
            HotelModel["GPT-4.1-mini Model"]
            HotelTools["Hotel Tools (Search, Price, Book)"]
            HotelState["Hotel State Management"]
        end
        
        subgraph WeatherAgent["Weather Assistant Agent"]
            direction TB
            WeatherModel["GPT-4.1-mini Model"]
            WeatherTools["Weather Tools (Current, Forecast)"]
        end
    end
    
    %% Handoff Tools
    subgraph HandoffTools["Agent Transfer Tools"]
        Flight2Hotel["transfer_to_hotel_assistant"]
        Flight2Weather["transfer_to_weather_assistant"]
        Hotel2Flight["transfer_to_flight_assistant"]
        Hotel2Weather["transfer_to_weather_assistant"]
        Weather2Flight["transfer_to_flight_assistant"]
        Weather2Hotel["transfer_to_hotel_assistant"]
    end

    %% External Tools & Services
    subgraph ExternalServices["External Services"]
        AmadeusAPI["Amadeus API (Flights & Hotels)"]
        OpenMeteoAPI["Open-Meteo API (Weather)"]
        BookingsDB["Bookings Database (SQLite)"]
    end

    %% State Management
    subgraph StateManagement["State Management"]
        SqliteCheckpointer["SQLite Checkpointer (swarm_state.sqlite)"]
        InMemoryStore["In-Memory Store (Flight Offers, Selections, etc.)"]
    end

    %% User interaction flow
    User["User"] --> Swarm
    
    %% Swarm routing
    Swarm --> FlightAgent
    Swarm --> HotelAgent
    Swarm --> WeatherAgent
    
    %% Agent execution paths
    FlightModel <--> FlightTools
    HotelModel <--> HotelTools
    WeatherModel <--> WeatherTools
    
    %% Handoff connections
    FlightAgent --> Flight2Hotel
    FlightAgent --> Flight2Weather
    HotelAgent --> Hotel2Flight
    HotelAgent --> Hotel2Weather
    WeatherAgent --> Weather2Flight
    WeatherAgent --> Weather2Hotel
    
    %% External service connections
    FlightTools --> AmadeusAPI
    FlightTools --> BookingsDB
    HotelTools --> AmadeusAPI
    HotelTools --> BookingsDB
    WeatherTools --> OpenMeteoAPI
    
    %% State connections
    FlightAgent --> FlightState
    HotelAgent --> HotelState
    FlightState --> InMemoryStore
    HotelState --> InMemoryStore
    Swarm --> SqliteCheckpointer
    
    %% Handoff execution paths
    Flight2Hotel --> HotelAgent
    Flight2Weather --> WeatherAgent
    Hotel2Flight --> FlightAgent
    Hotel2Weather --> WeatherAgent
    Weather2Flight --> FlightAgent
    Weather2Hotel --> HotelAgent
    
    %% Enhanced flight assistant
    subgraph EnhancedFlight["Enhanced Flight Assistant"]
        direction TB
        EFModel["GPT-4.1-mini Model"]
        EFStateTools["State Management Tools"]
        EFPrompt["Enhanced Flight Prompt"]
        EFHooks["Pre-model Hooks"]
    end
    
    FlightAgent --> EnhancedFlight
    EnhancedFlight --> EFStateTools
    EnhancedFlight --> EFHooks
    EFStateTools --> InMemoryStore
    
    %% Style definitions
    classDef agentClass fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    classDef nodeClass fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
    classDef serviceClass fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px
    classDef stateClass fill:#fff3e0,stroke:#e65100,stroke-width:2px
    classDef handoffClass fill:#fce4ec,stroke:#880e4f,stroke-width:2px
    
    class Swarm,FlightModel,HotelModel,WeatherModel,EFModel nodeClass
    class SwarmSystem,SwarmCoordinator,FlightAgent,HotelAgent,WeatherAgent,HandoffTools,EnhancedFlight agentClass
    class AmadeusAPI,OpenMeteoAPI,BookingsDB serviceClass
    class SqliteCheckpointer,InMemoryStore,FlightState,HotelState stateClass
    class Flight2Hotel,Flight2Weather,Hotel2Flight,Hotel2Weather,Weather2Flight,Weather2Hotel handoffClass
```

