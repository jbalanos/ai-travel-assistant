# Environment Variables Guide

This guide explains how environment variables are handled in the AI Travel Assistant for local development, Docker, and AWS deployment.

## Overview

The application requires several environment variables to function:
- **OPENAI_API_KEY** (required) - For LLM functionality
- **AMADEUS_API_KEY** (required) - For flight/hotel booking APIs
- **AMADEUS_API_SECRET** (required) - For Amadeus authentication

## Local Development (No Docker)

### Option 1: Export in shell
```bash
export OPENAI_API_KEY="sk-..."
export AMADEUS_API_KEY="..."
export AMADEUS_API_SECRET="..."

uv run python -m ai_travel_assistant.new_agent.cli
```

### Option 2: Use .env file with python-dotenv
Create a `.env` file (see `.env.example`) and the application will load it automatically.

```bash
cp .env.example .env
# Edit .env with your keys
uv run python -m ai_travel_assistant.new_agent.cli
```

## Docker - Local Development

### Method 1: Using .env file (Recommended)

**Step 1:** Create your .env file
```bash
make setup-env
# Edit .env with your actual API keys
```

**Step 2:** Run with automatic .env loading
```bash
make run-local
```

The Makefile automatically detects `.env` and uses `--env-file .env` flag.

### Method 2: Shell environment variables

If no `.env` file exists, the Makefile falls back to shell variables:

```bash
export OPENAI_API_KEY="sk-..."
export AMADEUS_API_KEY="..."
export AMADEUS_API_SECRET="..."

make run-local
```

### Method 3: Direct docker command with --env-file

```bash
docker run --rm -d \
  -p 8080:8080 \
  --env-file .env \
  -v $(pwd)/data:/app/data \
  travel-swarm:dev
```

### Method 4: Direct docker command with -e flags

```bash
docker run --rm -d \
  -p 8080:8080 \
  -e OPENAI_API_KEY="sk-..." \
  -e AMADEUS_API_KEY="..." \
  -e AMADEUS_API_SECRET="..." \
  -v $(pwd)/data:/app/data \
  travel-swarm:dev
```

## Docker - AWS ECR/ECS Deployment

When deploying to AWS, **DO NOT** bake secrets into the Docker image. Use AWS Secrets Manager or ECS environment variables.

### Option 1: AWS Secrets Manager (Recommended for Production)

1. **Store secrets in AWS Secrets Manager:**
```bash
aws secretsmanager create-secret \
  --name ai-travel-assistant/openai-key \
  --secret-string "sk-your-key" \
  --region eu-central-1

aws secretsmanager create-secret \
  --name ai-travel-assistant/amadeus-key \
  --secret-string "your-amadeus-key" \
  --region eu-central-1

aws secretsmanager create-secret \
  --name ai-travel-assistant/amadeus-secret \
  --secret-string "your-amadeus-secret" \
  --region eu-central-1
```

2. **Reference in Bedrock AgentCore or ECS Task Definition:**

For ECS:
```json
{
  "containerDefinitions": [{
    "secrets": [
      {
        "name": "OPENAI_API_KEY",
        "valueFrom": "arn:aws:secretsmanager:eu-central-1:ACCOUNT:secret:ai-travel-assistant/openai-key"
      },
      {
        "name": "AMADEUS_API_KEY",
        "valueFrom": "arn:aws:secretsmanager:eu-central-1:ACCOUNT:secret:ai-travel-assistant/amadeus-key"
      },
      {
        "name": "AMADEUS_API_SECRET",
        "valueFrom": "arn:aws:secretsmanager:eu-central-1:ACCOUNT:secret:ai-travel-assistant/amadeus-secret"
      }
    ]
  }]
}
```

For Bedrock AgentCore (check their documentation for exact syntax).

### Option 2: AWS Systems Manager Parameter Store

```bash
aws ssm put-parameter \
  --name "/ai-travel-assistant/openai-key" \
  --value "sk-your-key" \
  --type "SecureString" \
  --region eu-central-1
```

Then reference in ECS task definition using `valueFrom` with the parameter ARN.

### Option 3: ECS Environment Variables (Less Secure)

For non-production testing, you can set environment variables directly in ECS:

```json
{
  "containerDefinitions": [{
    "environment": [
      {
        "name": "OPENAI_API_KEY",
        "value": "sk-..."
      }
    ]
  }]
}
```

⚠️ **Warning:** This stores secrets in plaintext in your task definition.

## Data Folder and Volumes

### Local Docker Development

The Makefile mounts the local `data/` folder as a volume:

```bash
-v $(PWD)/data:/app/data
```

**Benefits:**
- SQLite databases persist between container restarts
- RAG index (ChromaDB) is accessible
- Changes to data are visible on your host machine

### Docker Image (Baked-in Data)

The Dockerfile copies the data folder into the image:

```dockerfile
COPY --chown=appuser:appuser data/faqs_pdf_index/ ./data/faqs_pdf_index/
COPY --chown=appuser:appuser data/FAQs.pdf ./data/FAQs.pdf
```

**What's included:**
- ✅ `data/faqs_pdf_index/` - ChromaDB RAG index (read-only)
- ✅ `data/FAQs.pdf` - FAQ source document
- ❌ `data/swarm_state.sqlite` - NOT included (created at runtime)
- ❌ `data/bookings.sqlite` - NOT included (created at runtime)

### AWS Deployment (Persistent Storage)

For AWS, you have several options for persistent data:

#### Option 1: Amazon EFS (Elastic File System)
Mount EFS to `/app/data` for shared, persistent storage across container restarts.

```json
{
  "mountPoints": [{
    "sourceVolume": "efs-data",
    "containerPath": "/app/data"
  }],
  "volumes": [{
    "name": "efs-data",
    "efsVolumeConfiguration": {
      "fileSystemId": "fs-xxxxx",
      "transitEncryption": "ENABLED"
    }
  }]
}
```

#### Option 2: Amazon RDS/Aurora (Database)
Replace SQLite with PostgreSQL/MySQL for production:
- Convert `swarm_state.sqlite` → PostgreSQL with LangGraph checkpointer
- Convert `bookings.sqlite` → RDS

#### Option 3: Ephemeral Storage (Stateless)
For truly stateless deployments:
- Remove SQLite memory (set `memory: NO_MEMORY` in `.bedrock_agentcore.yaml`)
- Keep only RAG index baked into image
- Each container restart = fresh state

## Security Best Practices

### ✅ DO:
- Use `.env` files for local development
- Add `.env` to `.gitignore` (already done)
- Use AWS Secrets Manager for production
- Rotate API keys regularly
- Use IAM roles for AWS service access

### ❌ DON'T:
- Commit `.env` files to git
- Use `ARG` for secrets in Dockerfile (they're visible in image layers)
- Hardcode API keys in code
- Store secrets in ECS environment variables (use Secrets Manager instead)
- Share `.env` files via email/Slack

## Troubleshooting

### Issue: "OPENAI_API_KEY not found"

**Local:**
```bash
# Check if .env exists
ls -la .env

# Check if key is in .env
grep OPENAI_API_KEY .env

# Recreate .env
make setup-env
```

**Docker:**
```bash
# Check if .env is being loaded
make run-local
# Look for: "Loading environment variables from .env file"

# Verify env vars inside container
docker exec travel-swarm-dev env | grep OPENAI
```

### Issue: "Permission denied" on data folder

The container runs as `appuser` (non-root). Ensure data folder is writable:

```bash
chmod 755 data/
chmod 644 data/*.sqlite 2>/dev/null || true
```

### Issue: RAG index not found

Ensure `data/faqs_pdf_index/` is copied into the image:

```bash
# Check Dockerfile includes:
# COPY --chown=appuser:appuser data/faqs_pdf_index/ ./data/faqs_pdf_index/

# Verify in running container
docker exec travel-swarm-dev ls -la /app/data/faqs_pdf_index/
```

## Quick Reference

| Scenario | Method | Command |
|----------|--------|---------|
| Local dev (no Docker) | .env file | `cp .env.example .env && uv run ...` |
| Docker local | .env file | `make setup-env && make run-local` |
| Docker local | Shell vars | `export KEY=... && make run-local` |
| Docker manual | --env-file | `docker run --env-file .env ...` |
| AWS Production | Secrets Manager | Configure in ECS/Bedrock |
| AWS Testing | ECS env vars | Set in task definition |

## Environment Variable Checklist

Before running:

- [ ] Created `.env` from `.env.example` (`make setup-env`)
- [ ] Filled in `OPENAI_API_KEY`
- [ ] Filled in `AMADEUS_API_KEY`
- [ ] Filled in `AMADEUS_API_SECRET`
- [ ] Added `.env` to `.gitignore` (✅ already done)
- [ ] Verified with `make check-env`

For AWS deployment:

- [ ] Created secrets in AWS Secrets Manager
- [ ] Configured IAM role with `secretsmanager:GetSecretValue` permission
- [ ] Referenced secrets in ECS task definition
- [ ] Verified container can access secrets
