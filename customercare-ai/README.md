# customercare-ai 🤝

An intelligent AI-powered customer support system using NLP, sentiment analysis, and Agentic AI to automate customer interactions.

## Features

- **Multi-Channel Support**: Email, chat, phone, social media, API
- **Automatic Ticket Classification**: Category and priority detection
- **Sentiment Analysis**: Real-time customer sentiment tracking
- **AI-Powered Responses**: Context-aware automated replies
- **Knowledge Base Integration**: RAG-based article retrieval
- **Real-time Chat**: WebSocket support for live conversations
- **Agent Assistance**: AI suggestions for human agents
- **Satisfaction Tracking**: CSAT scoring and analytics
- **Prometheus Metrics**: Built-in monitoring

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Channels   │────▶│  Ticket     │────▶│  Sentiment  │
│ (Email/Chat │     │  Creation   │     │  Analysis   │
│  Phone/API) │     │  & Routing  │     │             │
└─────────────┘     └─────────────┘     └─────────────┘
                                           │
                    ┌─────────────┐        │
                    │  Knowledge  │◀───────┤
                    │  Base (RAG) │        ▼
                    └─────────────┘  ┌─────────────┐
                                     │  AI Response│
                                     │  Generation │
                                     └─────────────┘
                                           │
                    ┌─────────────┐        │
                    │  Agent      │◀───────┤
                    │  Handoff    │        ▼
                    └─────────────┘  ┌─────────────┐
                                     │  Analytics  │
                                     │  & CSAT     │
                                     └─────────────┘
```

## Installation

```bash
git clone https://github.com/kurvashashanth/customercare-ai.git
cd customercare-ai

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env with your API keys
```

## Configuration

Create `.env` file:

```env
OPENAI_API_KEY=your_openai_key
DATABASE_URL=sqlite:///customercare.db
# Or PostgreSQL:
# DATABASE_URL=postgresql://user:pass@localhost/customercare
REDIS_URL=redis://localhost:6379
```

## Usage

### Start the Server

```bash
python main.py
```

Server runs at `http://localhost:8006`

API Documentation: `http://localhost:8006/docs`

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/metrics` | Prometheus metrics |
| POST | `/api/customers` | Create customer |
| GET | `/api/customers/{id}` | Get customer |
| POST | `/api/tickets` | Create ticket |
| GET | `/api/tickets` | List tickets |
| GET | `/api/tickets/{id}` | Get ticket details |
| PATCH | `/api/tickets/{id}` | Update ticket |
| POST | `/api/tickets/{id}/messages` | Add message |
| POST | `/api/chat` | Chat with AI |
| WS | `/ws/{ticket_id}` | Real-time chat |
| POST | `/api/knowledge` | Create KB article |
| GET | `/api/knowledge` | Search knowledge base |
| POST | `/api/tickets/{id}/satisfaction` | Submit CSAT |
| GET | `/api/analytics` | Analytics dashboard |
| GET | `/api/dashboard/summary` | Summary stats |

### Example: Create a Ticket

```bash
curl -X POST http://localhost:8006/api/tickets \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "cust_123",
    "subject": "Unable to login to my account",
    "description": "I have been trying to reset my password but the email never arrives. This is urgent as I need access for a meeting tomorrow.",
    "channel": "chat",
    "tags": ["login", "password", "urgent"]
  }'
```

Response:
```json
{
  "ticket_id": "TKT-A1B2C3D4",
  "status": "open",
  "message": "Ticket created"
}
```

### Example: Chat with AI Assistant

```bash
curl -X POST http://localhost:8006/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Hi, I need help with my billing",
    "customer_id": "cust_123"
  }'
```

Response:
```json
{
  "ticket_id": "TKT-E5F6G7H8",
  "response": "Hello! I'd be happy to help you with your billing inquiry. Could you please provide more details about what specific billing issue you're experiencing?",
  "sentiment": "neutral",
  "sentiment_score": 0.0
}
```

### Example: Real-time WebSocket Chat

```javascript
const ws = new WebSocket('ws://localhost:8006/ws/TKT-A1B2C3D4');

ws.onopen = () => {
  ws.send(JSON.stringify({
    type: 'message',
    content: 'I need help with my order',
    sender: 'John Doe'
  }));
};

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  if (data.type === 'message') {
    console.log(`${data.message.sender}: ${data.message.content}`);
  }
};
```

### Example: Create Knowledge Base Article

```bash
curl -X POST http://localhost:8006/api/knowledge \
  -H "Content-Type: application/json" \
  -d '{
    "title": "How to Reset Your Password",
    "content": "To reset your password: 1) Go to login page 2) Click 'Forgot Password' 3) Enter your email 4) Check your inbox for reset link 5) Follow the link to set new password",
    "category": "account",
    "tags": ["password", "reset", "login", "account"]
  }'
```

### Example: Submit Customer Satisfaction

```bash
curl -X POST http://localhost:8006/api/tickets/TKT-A1B2C3D4/satisfaction \
  -H "Content-Type: application/json" \
  -d '{
    "score": 5,
    "feedback": "Very helpful and quick response!"
  }'
```

### Example: Get Analytics

```bash
curl http://localhost:8006/api/analytics
```

Response:
```json
{
  "total_tickets": 1250,
  "open_tickets": 45,
  "resolved_tickets": 1180,
  "resolution_rate": 94.4,
  "avg_resolution_time_hours": 4.2,
  "avg_satisfaction": 4.3,
  "by_category": {
    "technical": 450,
    "billing": 320,
    "account": 280,
    "product": 120,
    "shipping": 80
  },
  "by_priority": {
    "medium": 600,
    "high": 350,
    "low": 200,
    "urgent": 80,
    "critical": 20
  },
  "sentiment_distribution": {
    "neutral": 500,
    "negative": 300,
    "positive": 250,
    "very_negative": 100,
    "very_positive": 100
  }
}
```

## Ticket Lifecycle

```
OPEN → IN_PROGRESS → WAITING_CUSTOMER → IN_PROGRESS → RESOLVED → CLOSED
              ↓
         WAITING_AGENT → IN_PROGRESS
              ↓
         ESCALATED → IN_PROGRESS
```

## Sentiment Analysis

| Label | Score Range | Action |
|-------|-------------|--------|
| `very_negative` | -1.0 to -0.6 | Immediate escalation |
| `negative` | -0.6 to -0.2 | Priority routing |
| `neutral` | -0.2 to 0.2 | Standard queue |
| `positive` | 0.2 to 0.6 | Standard queue |
| `very_positive` | 0.6 to 1.0 | Feedback collection |

## Categories & Priorities

**Categories**: billing, technical, account, product, shipping, refund, general, complaint

**Priorities**: low, medium, high, urgent, critical

## Project Structure

```
customercare-ai/
├── main.py              # FastAPI application
├── requirements.txt     # Dependencies
├── .env.example         # Environment template
├── customercare.db      # SQLite database
└── README.md
```

## Deployment

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "main.py"]
```

```bash
docker build -t customercare-ai .
docker run -p 8006:8006 --env-file .env customercare-ai
```

### With Redis & PostgreSQL

```yaml
# docker-compose.yml
version: '3.8'
services:
  customercare:
    build: .
    ports:
      - "8006:8006"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - DATABASE_URL=postgresql://user:pass@db:5432/customercare
      - REDIS_URL=redis://redis:6379
    depends_on:
      - db
      - redis
  db:
    image: postgres:15
    environment:
      - POSTGRES_DB=customercare
      - POSTGRES_USER=user
      - POSTGRES_PASSWORD=pass
  redis:
    image: redis:7-alpine
```

## Monitoring

Prometheus metrics at `/metrics`:

- `customercare_tickets_created_total` - Tickets by channel/priority
- `customercare_tickets_resolved_total` - Resolutions by type
- `customercare_response_latency_seconds` - AI response latency
- `customercare_satisfaction_score` - Average CSAT
- `customercare_active_conversations` - Live conversations
- `customercare_agent_workload` - Per-agent workload

## Alerting Rules

```yaml
groups:
- name: customercare
  rules:
  - alert: HighTicketVolume
    expr: rate(customercare_tickets_created_total[5m]) > 10
    for: 5m
  - alert: LowSatisfaction
    expr: customercare_satisfaction_score < 3.0
    for: 15m
  - alert: HighResponseLatency
    expr: histogram_quantile(0.95, customercare_response_latency_seconds) > 10
    for: 10m
  - alert: TicketBacklog
    expr: customercare_active_conversations > 100
    for: 15m
```

## Extending

### Custom Response Templates

```python
# Add to generate_response system prompt:
"""
Response templates:
- Greeting: "Hello {name}, thank you for contacting {company}..."
- Empathy: "I understand this is frustrating..."
- Resolution: "I've resolved this by..."
- Closing: "Is there anything else I can help with?"
"""
```

### Custom Integrations

```python
# Add webhook for external systems
@app.post("/webhook/{system}")
async def webhook(system: str, payload: dict):
    # Create ticket from external system
    pass
```

## Contributing

1. Fork the repository
2. Create feature branch
3. Add tests
4. Run linting
5. Submit PR

## License

MIT License

## Author

**Kurva Shashanth** - [GitHub](https://github.com/kurvashashanth)

---

*customercare-ai: Where customers feel heard.*