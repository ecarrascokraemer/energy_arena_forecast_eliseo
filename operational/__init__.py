"""Operational (live) forecasting and submission for the Energy Arena.

``schedule``  submission slots (9 information cut-offs of challenge 2) and lead times
``forecast``  model forecasts with data fallbacks, naive fallback, EXAA blend
``submit``    payloads, archive, state, submission to one account
Entry point: ``live_runner.py`` (dry run unless ``--live``).
"""
