flowchart TB
 subgraph MainAgent["Main Agent Graph"]
    direction TB
        QueryNode["Query Validation Node"]
        ControllerNode["Controller (Router) Node"]
        FinalizerNode["Finalizer Node"]
        State["State Management (AgentState)"]
  end
 subgraph FlightAgent["Flight Agent"]
    direction TB
        FlightController["Flight Controller (Phase Orchestrator)"]
        SlotsExpert["Slots Expert (Validation)"]
        SearchExpert["Search Expert (Flight APIs)"]
        ConfirmFlight["Confirm Flight Node"]
        TicketFinalizer["Ticket Finalizer Node"]
        BlackboardState["Blackboard State"]
  end
 subgraph WeatherAgent["Weather Agent"]
    direction TB
        ValidationNode["Validation Node"]
        WeatherToolNode["Weather Tool Node"]
        FinalizeNode["Finalize Node"]
  end
 subgraph SubAgents["Sub-Agent Graphs"]
    direction TB
        FlightAgent
        WeatherAgent
  end
 subgraph ExternalServices["External Tools & Services"]
        AmadeusAPI["Amadeus API (Flights/Locations)"]
        OpenMeteoAPI["Open-Meteo API (Weather)"]
        SQLiteDB["SQLite Database (Bookings)"]
  end
 subgraph CommonComponents["Common Components"]
        LLMService["LLM Service (OpenAI GPT-4o)"]
        Logger["Logger"]
        MLflowTracker["MLflow Tracker"]
  end
    QueryNode --> ControllerNode
    ControllerNode --> WeatherAgent & FlightAgent & FinalizerNode & State
    FlightController --> SlotsExpert
    SlotsExpert --> SearchExpert
    SearchExpert --> ConfirmFlight
    ConfirmFlight --> TicketFinalizer
    FlightController <--> BlackboardState
    TicketFinalizer --> BlackboardState
    ValidationNode --> WeatherToolNode
    WeatherToolNode --> FinalizeNode
    FlightAgent --> AmadeusAPI & SQLiteDB
    WeatherAgent --> OpenMeteoAPI
    MainAgent --> LLMService & Logger & MLflowTracker
    SubAgents --> LLMService & Logger & n1["Untitled Node"] & n2["Untitled Node"]
    MainAgent --> n3["Untitled Node"]

     QueryNode:::nodeClass
     ControllerNode:::nodeClass
     FinalizerNode:::nodeClass
     State:::stateClass
     FlightController:::nodeClass
     SlotsExpert:::nodeClass
     SearchExpert:::nodeClass
     ConfirmFlight:::nodeClass
     TicketFinalizer:::nodeClass
     BlackboardState:::stateClass
     ValidationNode:::nodeClass
     WeatherToolNode:::nodeClass
     FinalizeNode:::nodeClass
     FlightAgent:::agentClass
     WeatherAgent:::agentClass
     AmadeusAPI:::serviceClass
     OpenMeteoAPI:::serviceClass
     SQLiteDB:::serviceClass
     LLMService:::serviceClass
     Logger:::serviceClass
     MLflowTracker:::serviceClass
     MainAgent:::agentClass
     SubAgents:::agentClass
    classDef agentClass fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    classDef nodeClass fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
    classDef serviceClass fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px
    classDef stateClass fill:#fff3e0,stroke:#e65100,stroke-width:2px


