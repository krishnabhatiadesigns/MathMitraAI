# MathMitra Prototype User Guide

## Student demo

1. Start the FastAPI backend.
2. Start the Vite frontend.
3. Open `http://127.0.0.1:5173`.
4. Use **Try an adaptive question** to answer fraction questions.
5. Review the explanation and prerequisite recommendation.
6. Use **Ask for an explanation** to test the tutor fallback or configured Groq.

## Account access

Use **Sign in** to login or register. Demo accounts are not real student data.
Passwords must contain at least eight characters.

## Demo reset

Use **Reset demo progress** in the no-login demonstration section. It clears
prototype in-memory assessment state. It does not delete real SQLite account
or assessment records.

## Privacy

Do not enter real student identifiers or sensitive health, location or family
information into this prototype. The current prototype requires a formal child
privacy, security and safeguarding review before real deployment.
