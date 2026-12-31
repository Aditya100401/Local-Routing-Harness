# LLM Routing Harness — Product Spec

Sep 26, 2026 · @Adi

A personal-project spec for a local harness that routes prompts to a small or large LLM based on task complexity, built around a model-agnostic classifier interface so backends like Laya or GLiClass can be swapped without redesigning the system.

## Context

This is a personal project: a local routing harness with a chat UI (chats, projects, file uploads, memory) that automatically sends each prompt to a small or large LLM depending on how complex the task is.

Simple or execution-style prompts (formatting, quick lookups, boilerplate) go to a small local model (around 8B parameters) so responses come back fast and cheap. Research questions or heavy coding tasks go to a larger model that can reason more deeply.

The harness itself must be model-agnostic: the classifier that decides which model to use is a swappable component, not baked into the routing logic.

## Users

The user base is people who want to run the harness on their own setup for day-to-day LLM use.

What is required:

- One chat interface for everyday prompts, instead of switching between separate tools for small and large models
- Lower cost and latency on simple requests, without manually picking a smaller model every time
- A working example of a routing/classifier architecture he can point to and reason about, since this doubles as hands-on learning alongside his AI engineering job search

## Problem

Existing chat UIs (LibreChat, Open WebUI, and similar) let a person pick a model per chat, but none of them route a single prompt to a different model automatically based on complexity.

Existing routing frameworks (RouteLLM, NVIDIA's llm-router, and newer classifier models like GLiClass or Laya) solve the dispatch decision itself, but none of them ship a personal chat UI around it — they're building blocks, not a finished tool.

This project is explicitly about understanding, not just shipping: the point is to learn how classifier-based routing, calibration, and a model-agnostic architecture actually work by building one end to end, not to produce something polished or production-grade.

## Goals

- The harness classifies each prompt and dispatches it to the right-sized model without manual model selection
- The classifier backend can be swapped (for example GLiClass to Laya) through config alone, with no changes to the routing or chat logic — this is the real test of the model-agnostic design goal
- Simple prompts get a small-model response noticeably faster and cheaper than routing everything through the large model
- After building this, users can explain the real tradeoffs between at least two classifier approaches they tried (for example calibration quality, latency, self-hosting)

## Product surface area

&#91;embedded content: architecture · chat UI, routing harness, swappable classifier, two models\]

Four pieces sit behind the chat UI: a routing harness that owns the dispatch decision, a swappable classifier it consults for each prompt, and the LLMs that classifier's decision points to. Neither the classifier nor the models are fixed — both are configured, not hardcoded, so the harness can route to whichever LLMs you plug in, not just one fixed small/large pair.

## Acceptance criteria

- Open the chat UI and start a new chat, group chats into projects, upload files, and have memory persist across sessions
- Send a prompt without picking a model, and have it automatically routed based on complexity
- See which model (small or large) handled a given response
- Swap the classifier backend through a config setting, with no code changes elsewhere in the harness
- Override the automatic routing choice manually for a given prompt when needed

## Core workflows

&#91;embedded content: request flow · classify, branch, respond\]

Every prompt follows the same path: the classifier scores it, the harness branches on that score, and whichever model handles it returns its answer through the same chat UI the prompt came in on. The acceptance criteria above (auto-routing, seeing which model answered, manual override) are all checkpoints on this one path.

## Non-goals and constraints

- It may not be a multi-user product - this can be used by anyone who wants to setup a local use system.
- Not chasing state-of-the-art classifier accuracy — a working, swappable routing decision matters more than squeezing out the last few points of accuracy
- Not depending on a hosted classifier API (for example Jev) as the only option — the harness must work fully offline with a self-hosted classifier
- Not building a polished chat UI from scratch — reusing or forking an existing open-source UI (for example LibreChat) is fine and preferred over rebuilding one
- Not optimizing purely for the smallest footprint — trying more than one classifier backend, even once one is clearly "good enough," is in scope, since the learning is part of the goal
