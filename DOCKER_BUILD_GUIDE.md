# Docker Build & Deployment Guide

This guide covers building and deploying the AI Travel Assistant Bedrock AgentCore service using the provided Makefile.

## Prerequisites

1. **Docker with buildx support** (Docker 19.03+)
2. **AWS CLI configured** with credentials (`aws configure`)
3. **Make** (usually pre-installed on Linux/macOS)

## Quick Start

### Local Development

```bash
# Full local development workflow (build, run, test)
make dev

# Or step by step:
make build-local      # Build Docker image for your architecture
make run-local        # Run container on port 8080
make test-local       # Test the /ping endpoint
make logs            # View container logs
make stop-local      # Stop container
```

### AWS Deployment (Recommended)

```bash
# One command to build ARM64 and push to ECR
make deploy

# This will:
# 1. Setup Docker buildx
# 2. Login to ECR
# 3. Create ECR repository (if needed)
# 4. Build ARM64 image for AWS Graviton
# 5. Push to ECR with timestamped tag
```

## Configuration

Environment variables you can override:

```bash
# AWS Configuration
AWS_REGION=eu-central-1           # Default region
AWS_ACCOUNT_ID=<auto-detected>    # Your AWS account
ECR_REPO=ai-travel-assistant      # ECR repository name

# Docker Configuration
IMAGE_NAME=travel-swarm           # Local image name
LOCAL_TAG=dev                     # Local image tag

# Example with custom values:
AWS_REGION=us-east-1 ECR_REPO=my-travel-app make deploy
```

## Common Workflows

### 1. First-Time Setup

```bash
# Verify AWS credentials
make check-aws

# Setup Docker buildx (one-time)
make setup-buildx

# Create ECR repository
make ecr-create-repo
```

### 2. Local Development Iteration

```bash
# Build and run
make build-local run-local

# Make code changes, then rebuild
make build-local

# Restart container (automatically removes old one)
make run-local

# Test your changes
make test-invoke
```

### 3. Deploy to AWS

```bash
# For AWS Graviton (ARM64) - Recommended for Bedrock AgentCore
make deploy

# The output will show the image URI, e.g.:
# 481356446350.dkr.ecr.eu-central-1.amazonaws.com/ai-travel-assistant:py312-arm64-202510141530
```

### 4. Multi-Architecture Build

If you need the image to run on both local x86 and AWS ARM64:

```bash
make build-multi
```

This creates a single image tag that works on both architectures.

## Build Targets Explained

| Target | Description | When to Use |
|--------|-------------|-------------|
| `make dev` | Build, run, and test locally | Quick local testing |
| `make build-local` | Build for your current architecture | Local development |
| `make build-arm64` | Build ARM64 for AWS Graviton | AWS deployment |
| `make build-amd64` | Build AMD64 | x86 cloud environments |
| `make build-multi` | Build both ARM64 and AMD64 | Need both architectures |
| `make deploy` | Full AWS deployment (ARM64) | Production deployment |

## Testing

### Local Testing

```bash
# Start the service
make run-local

# Test health endpoint
make test-local

# Test with a real query
make test-invoke

# Or manually:
curl -X POST http://localhost:8080/invocations \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Book a flight from BOS to JFK on 2025-10-15"}'
```

### View Logs

```bash
# Follow logs in real-time
make logs

# Or directly:
docker logs -f travel-swarm-dev
```

## ECR Management

```bash
# List all images in ECR
make ecr-list-images

# Show detailed image info (size, push date)
make ecr-describe-images

# Login to ECR manually
make ecr-login
```

## Troubleshooting

### Issue: "exec format error"

**Cause:** Running an ARM64 image on x86 or vice versa.

**Solution:** Use `make build-local` which automatically detects your architecture.

### Issue: "AWS credentials not configured"

**Solution:**
```bash
aws configure
# Enter your AWS Access Key ID, Secret Key, and Region
```

### Issue: Docker buildx not available

**Solution:** Update Docker to version 19.03 or newer:
```bash
# Check Docker version
docker --version

# Install buildx plugin (if needed)
docker buildx install
```

### Issue: Port 8080 already in use

**Solution:**
```bash
# Stop the existing container
make stop-local

# Or stop all containers using port 8080
docker ps | grep 8080 | awk '{print $1}' | xargs docker stop
```

## Architecture-Specific Builds

### Detect Current Architecture

```bash
uname -m
# x86_64  -> AMD64
# aarch64 -> ARM64
```

### Build for Specific Platform

```bash
# AMD64 only
docker buildx build --platform linux/amd64 -t travel-swarm:amd64 --load .

# ARM64 only
docker buildx build --platform linux/arm64 -t travel-swarm:arm64 --load .
```

## CI/CD Integration

### GitHub Actions Example

```yaml
name: Deploy to AWS

on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3

      - name: Configure AWS credentials
        uses: aws-actions/configure-aws-credentials@v2
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: eu-central-1

      - name: Deploy to ECR
        run: make deploy
```

## Image Tags

The Makefile creates multiple tags for flexibility:

```
<ECR_URI>:py312-arm64-202510141530  # Timestamped (immutable)
<ECR_URI>:latest-arm64              # Latest ARM64
<ECR_URI>:latest                    # Latest overall
```

**Recommendation:** Use timestamped tags in production for reproducibility.

## Environment Variables in Container

When running locally, you can pass environment variables:

```bash
docker run --rm -d \
  -p 8080:8080 \
  -e OPENAI_API_KEY="your-key" \
  -e AMADEUS_API_KEY="your-key" \
  -e AMADEUS_API_SECRET="your-secret" \
  travel-swarm:dev
```

Or modify the `run-local` target in the Makefile.

## Cleanup

```bash
# Stop and remove local container
make clean

# Remove buildx builder
make clean-buildx

# Remove all local Docker images (use with caution)
docker system prune -a
```

## Useful Commands

```bash
# Show current configuration
make info

# Show all available targets
make help

# Show quick reference
make quick-reference
```

## Production Checklist

- [ ] AWS credentials configured (`make check-aws`)
- [ ] ECR repository created (`make ecr-create-repo`)
- [ ] Environment variables configured in container
- [ ] Build ARM64 image (`make build-arm64`)
- [ ] Image pushed to ECR (done automatically)
- [ ] Update Bedrock AgentCore config with image URI
- [ ] Test `/ping` endpoint after deployment
- [ ] Monitor CloudWatch logs

## Support

For issues or questions:
1. Check the [Dockerfile](Dockerfile) for build configuration
2. Review [bedrock_entrypoint.py](bedrock_entrypoint.py) for runtime behavior
3. See [BEDROCK_INTEGRATION.md](BEDROCK_INTEGRATION.md) for architecture details