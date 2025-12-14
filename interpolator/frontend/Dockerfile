# Frontend Dockerfile for 5D Interpolator
FROM node:20-slim

ARG NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
ENV NEXT_PUBLIC_API_BASE_URL=${NEXT_PUBLIC_API_BASE_URL}

# Set working directory
WORKDIR /app

# Copy package files
COPY package.json package-lock.json ./

# Install dependencies
RUN npm ci

# Copy source files
COPY next.config.ts .
COPY tsconfig.json .
COPY eslint.config.mjs .
COPY postcss.config.mjs .
COPY tailwind.config.ts* .
COPY src ./src
COPY public ./public

# Build the Next.js app
RUN npm run build

# Expose port and run the application
EXPOSE 3000

ENV PORT=3000
ENV HOST=0.0.0.0
CMD ["npm", "start"]