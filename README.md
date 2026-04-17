# Shakespeare LSTM Text Generator

## Overview
LSTM model trained on Shakespeare's Complete Works to generate Shakespeare-like text.

## Setup
1. Activate venv: `c:/Project/shakespeare_lstm/venv/Scripts/activate`
2. Install deps: `pip install -r requirements.txt`
3. Run: `python lstm_text_gen.py`

## Features
- Char-level generation
- Cleans Gutenberg header/punctuation
- Early stopping, dropout
- Multiple seeds/samples saved to `generated_text.txt`
- Training plots: `training_history.png`

## Dataset
Shakespeare's Complete Works: https://www.gutenberg.org/ebooks/100 (pg100.txt)

## Bonus Experiments
Edit `lstm_text_gen.py`:
- seq_len=60/100
- LSTM(512), add layer
- temperature=0.5 (coherent), 1.0 (creative)
- epochs=50

Model trains ~10-30min CPU, generates Elizabethan-style text!
