"""
customercare-ai: Intelligent AI-Powered Customer Support System
Uses NLP, sentiment analysis, and Agentic AI to automate customer interactions.
"""

import os
import json
import asyncio
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Literal
from dataclasses import dataclass, field
from enum import Enum
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Form, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
import openai
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float, Boolean, Enum as SQLEnum
from sqlalchemy.orm import declarative_base, sessionmaker
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from fastapi.responses import Response

load_dotenv()

app = FastAPI(
    title="customercare-ai",
    description="Intelligent AI-Powered Customer Support System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///customercare.db")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

TICKETS_CREATED = Counter('customercare_tickets_created_total', 'Tickets created', ['channel', 'priority'])
TICKETS_RESOLVED = Counter('customercare_tickets_resolved_total', 'Tickets resolved', ['resolution_type'])
RESPONSE_LATENCY = Histogram('customercare_response_latency_seconds', 'Response generation latency')
CUSTOMER_SATISFACTION = Gauge('customercare_satisfaction_score', 'Average customer satisfaction')
ACTIVE_CONVERSATIONS = Gauge('customercare_active_conversations', 'Active conversations')
AGENT_WORKLOAD = Gauge('customercare_agent_workload', 'Agent workload', ['agent_id'])


class TicketStatus(str, Enum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    WAITING_CUSTOMER = "waiting_customer"
    WAITING_AGENT = "waiting_agent"
    RESOLVED = "resolved"
    CLOSED = "closed"
    ESCALATED = "escalated"


class TicketPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"
    CRITICAL = "critical"


class TicketCategory(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    PRODUCT = "product"
    SHIPPING = "shipping"
    REFUND = "refund"
    GENERAL = "general"
    COMPLAINT = "complaint"


class SentimentLabel(str, Enum):
    VERY_NEGATIVE = "very_negative"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"
    VERY_POSITIVE = "very_positive"


class Channel(str, Enum):
    EMAIL = "email"
    CHAT = "chat"
    PHONE = "phone"
    SOCIAL = "social"
    API = "api"


@dataclass
class Customer:
    id: str
    name: str
    email: str
    phone: Optional[str] = None
    tier: str = "standard"
    history: List[Dict] = field(default_factory=list)
    preferences: Dict = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class Ticket:
    id: str
    customer_id: str
    subject: str
    description: str
    status: TicketStatus = TicketStatus.OPEN
    priority: TicketPriority = TicketPriority.MEDIUM
    category: TicketCategory = TicketCategory.GENERAL
    channel: Channel = Channel.API
    assigned_agent: Optional[str] = None
    sentiment: SentimentLabel = SentimentLabel.NEUTRAL
    sentiment_score: float = 0.0
    tags: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    resolved_at: Optional[datetime] = None
    resolution: Optional[str] = None
    satisfaction_score: Optional[int] = None
    metadata: Dict = field(default_factory=dict)


@dataclass
class Message:
    id: str
    ticket_id: str
    sender: str
    sender_type: str
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    sentiment: Optional[SentimentLabel] = None
    metadata: Dict = field(default_factory=dict)


@dataclass
class KnowledgeArticle:
    id: str
    title: str
    content: str
    category: TicketCategory
    tags: List[str]
    views: int = 0
    helpful_votes: int = 0
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)


class TicketCreate(BaseModel):
    customer_id: str
    subject: str
    description: str
    priority: TicketPriority = TicketPriority.MEDIUM
    category: TicketCategory = TicketCategory.GENERAL
    channel: Channel = Channel.API
    tags: List[str] = []


class TicketUpdate(BaseModel):
    status: Optional[TicketStatus] = None
    priority: Optional[TicketPriority] = None
    category: Optional[TicketCategory] = None
    assigned_agent: Optional[str] = None
    tags: Optional[List[str]] = None


class MessageCreate(BaseModel):
    ticket_id: str
    sender: str
    sender_type: str
    content: str


class ChatRequest(BaseModel):
    message: str
    customer_id: Optional[str] = None
    ticket_id: Optional[str] = None
    context: Dict = {}


class KnowledgeArticleCreate(BaseModel):
    title: str
    content: str
    category: TicketCategory
    tags: List[str] = []


class SatisfactionRequest(BaseModel):
    ticket_id: str
    score: int = Field(ge=1, le=5)
    feedback: Optional[str] = None


tickets_db: Dict[str, Ticket] = {}
messages_db: Dict[str, List[Message]] = {}
customers_db: Dict[str, Customer] = {}
knowledge_db: Dict[str, KnowledgeArticle] = {}
active_websockets: Dict[str, WebSocket] = {}


def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    return openai.AsyncOpenAI(api_key=api_key)


async def analyze_sentiment(text: str) -> tuple:
    client = get_openai_client()
    if not client:
        return SentimentLabel.NEUTRAL, 0.0

    try:
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Analyze sentiment of customer message. Return JSON: {\"sentiment\": \"very_negative|negative|neutral|positive|very_positive\", \"score\": -1.0 to 1.0}"},
                {"role": "user", "content": text}
            ],
            temperature=0.1,
            max_tokens=100
        )
        result = json.loads(response.choices[0].message.content)
        return SentimentLabel(result["sentiment"]), float(result["score"])
    except:
        return SentimentLabel.NEUTRAL, 0.0


async def categorize_ticket(subject: str, description: str) -> tuple:
    client = get_openai_client()
    if not client:
        return TicketCategory.GENERAL, TicketPriority.MEDIUM

    try:
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Categorize support ticket. Return JSON: {\"category\": \"billing|technical|account|product|shipping|refund|general|complaint\", \"priority\": \"low|medium|high|urgent|critical\"}"},
                {"role": "user", "content": f"Subject: {subject}\nDescription: {description}"}
            ],
            temperature=0.1,
            max_tokens=100
        )
        result = json.loads(response.choices[0].message.content)
        return TicketCategory(result["category"]), TicketPriority(result["priority"])
    except:
        return TicketCategory.GENERAL, TicketPriority.MEDIUM


async def generate_response(ticket: Ticket, messages: List[Message], knowledge: List[KnowledgeArticle]) -> str:
    client = get_openai_client()
    if not client:
        return "Thank you for contacting support. An agent will assist you shortly."

    knowledge_context = "\n".join([f"- {k.title}: {k.content[:200]}" for k in knowledge[:3]])

    conversation = "\n".join([f"{m.sender_type}: {m.content}" for m in messages[-5:]])

    system_prompt = f"""You are a helpful customer support agent. Respond professionally and empathetically.

    Ticket: {ticket.subject}
    Category: {ticket.category.value}
    Customer Sentiment: {ticket.sentiment.value}

    Relevant Knowledge:
    {knowledge_context}

    Conversation History:
    {conversation}

    Guidelines:
    - Be empathetic and professional
    - Provide actionable solutions
    - Reference knowledge base when relevant
    - Ask clarifying questions if needed
    - Keep responses concise but complete"""

    try:
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": messages[-1].content if messages else "Initial contact"}
            ],
            temperature=0.7,
            max_tokens=500
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"I apologize for the technical difficulty. Please hold while I connect you with an agent. Error: {str(e)}"


async def find_relevant_knowledge(query: str, category: TicketCategory) -> List[KnowledgeArticle]:
    relevant = []
    query_lower = query.lower()
    for article in knowledge_db.values():
        if article.category == category:
            score = sum(1 for tag in article.tags if tag.lower() in query_lower)
            score += 1 if query_lower in article.title.lower() else 0
            score += 1 if query_lower in article.content.lower() else 0
            if score > 0:
                relevant.append((article, score))

    relevant.sort(key=lambda x: x[1], reverse=True)
    return [a for a, s in relevant[:5]]


async def auto_respond_ticket(ticket_id: str):
    ticket = tickets_db.get(ticket_id)
    if not ticket:
        return

    messages = messages_db.get(ticket_id, [])
    knowledge = await find_relevant_knowledge(ticket.description, ticket.category)

    response = await generate_response(ticket, messages, knowledge)

    msg = Message(
        id=str(uuid.uuid4())[:8],
        ticket_id=ticket_id,
        sender="AI Assistant",
        sender_type="agent",
        content=response
    )

    if ticket_id not in messages_db:
        messages_db[ticket_id] = []
    messages_db[ticket_id].append(msg)

    ticket.status = TicketStatus.WAITING_CUSTOMER
    ticket.updated_at = datetime.now()

    if ticket_id in active_websockets:
        await active_websockets[ticket_id].send_json({
            "type": "message",
            "message": {
                "id": msg.id,
                "sender": msg.sender,
                "sender_type": msg.sender_type,
                "content": msg.content,
                "timestamp": msg.timestamp.isoformat()
            }
        })


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("customercare-ai started")
    yield
    print("customercare-ai stopped")


app = FastAPI(
    title="customercare-ai",
    description="Intelligent AI-Powered Customer Support System",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "name": "customercare-ai",
        "version": "1.0.0",
        "description": "Intelligent AI-Powered Customer Support System",
        "endpoints": {
            "tickets": "/api/tickets",
            "messages": "/api/tickets/{id}/messages",
            "chat": "/api/chat",
            "knowledge": "/api/knowledge",
            "customers": "/api/customers",
            "analytics": "/api/analytics",
            "websocket": "/ws/{ticket_id}"
        }
    }


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type="text/plain")


@app.post("/api/customers")
async def create_customer(customer: Customer):
    customers_db[customer.id] = customer
    return {"id": customer.id, "message": "Customer created"}


@app.get("/api/customers/{customer_id}")
async def get_customer(customer_id: str):
    customer = customers_db.get(customer_id)
    if not customer:
        raise HTTPException(404, "Customer not found")

    customer_tickets = [t for t in tickets_db.values() if t.customer_id == customer_id]

    return {
        "id": customer.id,
        "name": customer.name,
        "email": customer.email,
        "phone": customer.phone,
        "tier": customer.tier,
        "ticket_count": len(customer_tickets),
        "open_tickets": sum(1 for t in customer_tickets if t.status in [TicketStatus.OPEN, TicketStatus.IN_PROGRESS]),
        "created_at": customer.created_at.isoformat()
    }


@app.post("/api/tickets")
async def create_ticket(ticket_data: TicketCreate, background_tasks: BackgroundTasks):
    ticket_id = f"TKT-{str(uuid.uuid4())[:8].upper()}"

    sentiment, sentiment_score = await analyze_sentiment(ticket_data.description)
    category, priority = await categorize_ticket(ticket_data.subject, ticket_data.description)

    ticket = Ticket(
        id=ticket_id,
        customer_id=ticket_data.customer_id,
        subject=ticket_data.subject,
        description=ticket_data.description,
        priority=priority if ticket_data.priority == TicketPriority.MEDIUM else ticket_data.priority,
        category=category,
        channel=ticket_data.channel,
        sentiment=sentiment,
        sentiment_score=sentiment_score,
        tags=ticket_data.tags
    )

    tickets_db[ticket_id] = ticket
    messages_db[ticket_id] = []

    TICKETS_CREATED.labels(channel=ticket_data.channel.value, priority=priority.value).inc()
    ACTIVE_CONVERSATIONS.inc()

    background_tasks.add_task(auto_respond_ticket, ticket_id)

    return {"ticket_id": ticket_id, "status": ticket.status.value, "message": "Ticket created"}


@app.get("/api/tickets")
async def list_tickets(
    status: Optional[TicketStatus] = None,
    customer_id: Optional[str] = None,
    assigned_agent: Optional[str] = None,
    limit: int = 50
):
    filtered = list(tickets_db.values())

    if status:
        filtered = [t for t in filtered if t.status == status]
    if customer_id:
        filtered = [t for t in filtered if t.customer_id == customer_id]
    if assigned_agent:
        filtered = [t for t in filtered if t.assigned_agent == assigned_agent]

    filtered.sort(key=lambda x: x.created_at, reverse=True)

    return {
        "tickets": [
            {
                "id": t.id,
                "customer_id": t.customer_id,
                "subject": t.subject,
                "status": t.status.value,
                "priority": t.priority.value,
                "category": t.category.value,
                "sentiment": t.sentiment.value,
                "assigned_agent": t.assigned_agent,
                "created_at": t.created_at.isoformat(),
                "updated_at": t.updated_at.isoformat()
            }
            for t in filtered[:limit]
        ],
        "total": len(filtered)
    }


@app.get("/api/tickets/{ticket_id}")
async def get_ticket(ticket_id: str):
    ticket = tickets_db.get(ticket_id)
    if not ticket:
        raise HTTPException(404, "Ticket not found")

    messages = messages_db.get(ticket_id, [])

    return {
        "id": ticket.id,
        "customer_id": ticket.customer_id,
        "subject": ticket.subject,
        "description": ticket.description,
        "status": ticket.status.value,
        "priority": ticket.priority.value,
        "category": ticket.category.value,
        "channel": ticket.channel.value,
        "assigned_agent": ticket.assigned_agent,
        "sentiment": ticket.sentiment.value,
        "sentiment_score": ticket.sentiment_score,
        "tags": ticket.tags,
        "resolution": ticket.resolution,
        "satisfaction_score": ticket.satisfaction_score,
        "created_at": ticket.created_at.isoformat(),
        "updated_at": ticket.updated_at.isoformat(),
        "resolved_at": ticket.resolved_at.isoformat() if ticket.resolved_at else None,
        "messages": [
            {
                "id": m.id,
                "sender": m.sender,
                "sender_type": m.sender_type,
                "content": m.content,
                "timestamp": m.timestamp.isoformat(),
                "sentiment": m.sentiment.value if m.sentiment else None
            }
            for m in messages
        ]
    }


@app.patch("/api/tickets/{ticket_id}")
async def update_ticket(ticket_id: str, update: TicketUpdate):
    ticket = tickets_db.get(ticket_id)
    if not ticket:
        raise HTTPException(404, "Ticket not found")

    if update.status:
        ticket.status = update.status
        if update.status == TicketStatus.RESOLVED:
            ticket.resolved_at = datetime.now()
            TICKETS_RESOLVED.labels(resolution_type="agent").inc()
            ACTIVE_CONVERSATIONS.dec()
        elif update.status == TicketStatus.CLOSED:
            ACTIVE_CONVERSATIONS.dec()

    if update.priority:
        ticket.priority = update.priority
    if update.category:
        ticket.category = update.category
    if update.assigned_agent:
        ticket.assigned_agent = update.assigned_agent
    if update.tags:
        ticket.tags = update.tags

    ticket.updated_at = datetime.now()
    return {"message": "Ticket updated", "ticket_id": ticket_id}


@app.post("/api/tickets/{ticket_id}/messages")
async def add_message(ticket_id: str, message: MessageCreate, background_tasks: BackgroundTasks):
    ticket = tickets_db.get(ticket_id)
    if not ticket:
        raise HTTPException(404, "Ticket not found")

    sentiment, sentiment_score = await analyze_sentiment(message.content)

    msg = Message(
        id=str(uuid.uuid4())[:8],
        ticket_id=ticket_id,
        sender=message.sender,
        sender_type=message.sender_type,
        content=message.content,
        sentiment=sentiment
    )

    if ticket_id not in messages_db:
        messages_db[ticket_id] = []
    messages_db[ticket_id].append(msg)

    if message.sender_type == "customer":
        ticket.status = TicketStatus.IN_PROGRESS
        ticket.sentiment = sentiment
        ticket.sentiment_score = sentiment_score

        background_tasks.add_task(auto_respond_ticket, ticket_id)
    elif message.sender_type == "agent":
        ticket.status = TicketStatus.WAITING_CUSTOMER

    ticket.updated_at = datetime.now()

    if ticket_id in active_websockets:
        await active_websockets[ticket_id].send_json({
            "type": "message",
            "message": {
                "id": msg.id,
                "sender": msg.sender,
                "sender_type": msg.sender_type,
                "content": msg.content,
                "timestamp": msg.timestamp.isoformat(),
                "sentiment": msg.sentiment.value if msg.sentiment else None
            }
        })

    return {"message_id": msg.id, "message": "Message added"}


@app.post("/api/chat")
async def chat(request: ChatRequest, background_tasks: BackgroundTasks):
    ticket_id = request.ticket_id

    if not ticket_id:
        ticket_id = f"TKT-{str(uuid.uuid4())[:8].upper()}"
        ticket = Ticket(
            id=ticket_id,
            customer_id=request.customer_id or "anonymous",
            subject="Chat Session",
            description=request.message,
            channel=Channel.CHAT
        )
        tickets_db[ticket_id] = ticket
        messages_db[ticket_id] = []
    else:
        ticket = tickets_db.get(ticket_id)
        if not ticket:
            raise HTTPException(404, "Ticket not found")

    sentiment, sentiment_score = await analyze_sentiment(request.message)

    user_msg = Message(
        id=str(uuid.uuid4())[:8],
        ticket_id=ticket_id,
        sender=request.customer_id or "Customer",
        sender_type="customer",
        content=request.message,
        sentiment=sentiment
    )
    messages_db[ticket_id].append(user_msg)

    knowledge = await find_relevant_knowledge(request.message, ticket.category)
    response = await generate_response(ticket, messages_db[ticket_id], knowledge)

    agent_msg = Message(
        id=str(uuid.uuid4())[:8],
        ticket_id=ticket_id,
        sender="AI Assistant",
        sender_type="agent",
        content=response
    )
    messages_db[ticket_id].append(agent_msg)

    ticket.updated_at = datetime.now()

    return {
        "ticket_id": ticket_id,
        "response": response,
        "sentiment": sentiment.value,
        "sentiment_score": sentiment_score
    }


@app.websocket("/ws/{ticket_id}")
async def websocket_endpoint(websocket: WebSocket, ticket_id: str):
    await websocket.accept()

    if ticket_id not in tickets_db:
        await websocket.send_json({"type": "error", "message": "Ticket not found"})
        await websocket.close()
        return

    active_websockets[ticket_id] = websocket

    try:
        messages = messages_db.get(ticket_id, [])
        await websocket.send_json({
            "type": "history",
            "messages": [
                {
                    "id": m.id,
                    "sender": m.sender,
                    "sender_type": m.sender_type,
                    "content": m.content,
                    "timestamp": m.timestamp.isoformat(),
                    "sentiment": m.sentiment.value if m.sentiment else None
                }
                for m in messages
            ]
        })

        while True:
            data = await websocket.receive_json()

            if data.get("type") == "message":
                message_content = data["content"]
                sender = data.get("sender", "Customer")

                sentiment, sentiment_score = await analyze_sentiment(message_content)

                msg = Message(
                    id=str(uuid.uuid4())[:8],
                    ticket_id=ticket_id,
                    sender=sender,
                    sender_type="customer",
                    content=message_content,
                    sentiment=sentiment
                )
                messages_db[ticket_id].append(msg)

                ticket = tickets_db[ticket_id]
                ticket.status = TicketStatus.IN_PROGRESS
                ticket.sentiment = sentiment
                ticket.sentiment_score = sentiment_score
                ticket.updated_at = datetime.now()

                await websocket.send_json({
                    "type": "message",
                    "message": {
                        "id": msg.id,
                        "sender": msg.sender,
                        "sender_type": msg.sender_type,
                        "content": msg.content,
                        "timestamp": msg.timestamp.isoformat(),
                        "sentiment": msg.sentiment.value
                    }
                })

                knowledge = await find_relevant_knowledge(message_content, ticket.category)
                response = await generate_response(ticket, messages_db[ticket_id], knowledge)

                agent_msg = Message(
                    id=str(uuid.uuid4())[:8],
                    ticket_id=ticket_id,
                    sender="AI Assistant",
                    sender_type="agent",
                    content=response
                )
                messages_db[ticket_id].append(agent_msg)

                await websocket.send_json({
                    "type": "message",
                    "message": {
                        "id": agent_msg.id,
                        "sender": agent_msg.sender,
                        "sender_type": agent_msg.sender_type,
                        "content": agent_msg.content,
                        "timestamp": agent_msg.timestamp.isoformat()
                    }
                })

    except WebSocketDisconnect:
        pass
    finally:
        if ticket_id in active_websockets:
            del active_websockets[ticket_id]


@app.post("/api/knowledge")
async def create_knowledge_article(article: KnowledgeArticleCreate):
    article_id = f"KB-{str(uuid.uuid4())[:8].upper()}"

    kb = KnowledgeArticle(
        id=article_id,
        title=article.title,
        content=article.content,
        category=article.category,
        tags=article.tags
    )

    knowledge_db[article_id] = kb
    return {"id": article_id, "message": "Knowledge article created"}


@app.get("/api/knowledge")
async def list_knowledge(category: Optional[TicketCategory] = None, search: Optional[str] = None):
    articles = list(knowledge_db.values())

    if category:
        articles = [a for a in articles if a.category == category]

    if search:
        search_lower = search.lower()
        articles = [a for a in articles if search_lower in a.title.lower() or search_lower in a.content.lower()]

    articles.sort(key=lambda x: x.updated_at, reverse=True)

    return {
        "articles": [
            {
                "id": a.id,
                "title": a.title,
                "category": a.category.value,
                "tags": a.tags,
                "views": a.views,
                "helpful_votes": a.helpful_votes,
                "created_at": a.created_at.isoformat(),
                "updated_at": a.updated_at.isoformat()
            }
            for a in articles
        ]
    }


@app.get("/api/knowledge/{article_id}")
async def get_knowledge_article(article_id: str):
    article = knowledge_db.get(article_id)
    if not article:
        raise HTTPException(404, "Article not found")

    article.views += 1
    return {
        "id": article.id,
        "title": article.title,
        "content": article.content,
        "category": article.category.value,
        "tags": article.tags,
        "views": article.views,
        "helpful_votes": article.helpful_votes,
        "created_at": article.created_at.isoformat(),
        "updated_at": article.updated_at.isoformat()
    }


@app.post("/api/tickets/{ticket_id}/satisfaction")
async def submit_satisfaction(ticket_id: str, request: SatisfactionRequest):
    ticket = tickets_db.get(ticket_id)
    if not ticket:
        raise HTTPException(404, "Ticket not found")

    ticket.satisfaction_score = request.score

    scores = [t.satisfaction_score for t in tickets_db.values() if t.satisfaction_score]
    if scores:
        CUSTOMER_SATISFACTION.set(sum(scores) / len(scores))

    return {"message": "Satisfaction recorded", "ticket_id": ticket_id}


@app.get("/api/analytics")
async def get_analytics():
    total_tickets = len(tickets_db)
    open_tickets = sum(1 for t in tickets_db.values() if t.status in [TicketStatus.OPEN, TicketStatus.IN_PROGRESS])
    resolved_tickets = sum(1 for t in tickets_db.values() if t.status == TicketStatus.RESOLVED)

    by_category = {}
    for t in tickets_db.values():
        by_category[t.category.value] = by_category.get(t.category.value, 0) + 1

    by_priority = {}
    for t in tickets_db.values():
        by_priority[t.priority.value] = by_priority.get(t.priority.value, 0) + 1

    by_channel = {}
    for t in tickets_db.values():
        by_channel[t.channel.value] = by_channel.get(t.channel.value, 0) + 1

    sentiment_dist = {}
    for t in tickets_db.values():
        sentiment_dist[t.sentiment.value] = sentiment_dist.get(t.sentiment.value, 0) + 1

    avg_resolution_time = 0
    resolved_with_time = [t for t in tickets_db.values() if t.resolved_at and t.created_at]
    if resolved_with_time:
        avg_resolution_time = sum(
            (t.resolved_at - t.created_at).total_seconds() / 3600
            for t in resolved_with_time
        ) / len(resolved_with_time)

    satisfaction_scores = [t.satisfaction_score for t in tickets_db.values() if t.satisfaction_score]
    avg_satisfaction = sum(satisfaction_scores) / len(satisfaction_scores) if satisfaction_scores else 0

    return {
        "total_tickets": total_tickets,
        "open_tickets": open_tickets,
        "resolved_tickets": resolved_tickets,
        "resolution_rate": resolved_tickets / max(total_tickets, 1) * 100,
        "avg_resolution_time_hours": round(avg_resolution_time, 2),
        "avg_satisfaction": round(avg_satisfaction, 2),
        "by_category": by_category,
        "by_priority": by_priority,
        "by_channel": by_channel,
        "sentiment_distribution": sentiment_dist
    }


@app.get("/api/dashboard/summary")
async def dashboard_summary():
    return {
        "active_conversations": len(active_websockets),
        "open_tickets": sum(1 for t in tickets_db.values() if t.status in [TicketStatus.OPEN, TicketStatus.IN_PROGRESS]),
        "tickets_today": sum(1 for t in tickets_db.values() if t.created_at.date() == datetime.now().date()),
        "avg_satisfaction": CUSTOMER_SATISFACTION._value.get() if hasattr(CUSTOMER_SATISFACTION, '_value') else 0,
        "total_customers": len(customers_db),
        "knowledge_articles": len(knowledge_db)
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8006)
