# Checklist

Goal: a dark site that shows the whole path from the physical power system, through a forecast with a range, to decisions. Western Denmark (DK1) only.

A box is ticked when the step works, is tested, and is live. Steps are in build order: later ones use earlier ones.

## 1. Look
- [x] Dark colours on both pages, charts and film
- [x] Thin lines framing the page and its parts
- [x] Display font for headings
- [x] Opening scene: wind turbines and sea drawn in text characters (the blades follow the live wind reading)

## 2. Forecast as a range, not one number
- [x] For every 15 minutes: a low, middle and high price, learned only from earlier forecast errors
- [x] Check on unseen days: does the 80% range hold about 80% of prices? Also by hour and on windy or calm days
- [x] Show the range as a band on the price chart
- [x] Add the check to the benchmarks page

## 3. Risk from the forecast
- [x] Possible loss tomorrow for a position or battery plan, from the range (expected shortfall as well as value at risk)
- [x] Compare with the usual method that only looks at past prices
- [x] Count how often losses went past the limit

## 4. Trading with the range
- [x] Smaller positions when the range is wide, none when the edge is inside it
- [x] Battery plan that accounts for uncertainty
- [x] Test both against the current rules on unseen days
- [x] Download the forecast as CSV for use in another model

## 5. A forecast every day
- [x] Collect the day's inputs before the auction closes at 12:00
- [x] Run the model on a schedule and store each forecast with its time, so it cannot be changed afterwards
- [x] "Tomorrow" on the front page, and a running score against actual prices
- [x] Say clearly when inputs are missing or late

## 6. Events before prices
- [x] Collect outage messages for power plants and cables, with the time each was published
- [x] Measure what prices did after earlier outages
- [x] Try outages as a model input; keep them only if unseen days improve (they did not, so they are left out)
- [x] List of current outages (no expected effect shown: none could be measured)

## 7. A model on every stage
- [x] Production: wind and solar output (kept: helps the price forecast, and replaces an official forecast that comes out too late)
- [x] Transport: flow on the cables to Norway, Sweden, Germany, the Netherlands and Great Britain
- [x] Storage: Norway's water reservoirs and Denmark's gas stores (Sweden's reservoirs not included)
- [x] Demand: consumption
- [x] For each: score against the official forecast where there is one, and keep it only if it helps the price forecast (cables, storage and demand did not)
- [x] Retrain the 15-minute forecast on inputs that were all public before the auction

## 8. Access for programs and AI agents
- [x] Documented address that returns the forecast, range and risk
- [x] MCP server, so an AI assistant can ask for them
- [x] Limits on use, and the time and version of the forecast in every answer

## 9. Tell the story on the front page
- [x] Dotted map of DK1 with wind turbines and cables
- [x] Weather points on the map
- [x] The stages from production to demand, each with its own live number
- [x] Three-layer picture (data, structure, range), drawn from real results
- [x] What set the price today, explained from the day's data
- [ ] Contact button (needs the LinkedIn address)

## 10. Side project: oil stocks from space
Cushing, Oklahoma, stores much of the US crude oil in tanks with floating roofs. The lower the roof, the longer the shadow inside the tank.
- [x] Collect free satellite images (Sentinel-2) and tank outlines
- [x] Measure the shadow in each tank
- [x] Estimate the total stock, scored on later weeks against the official US figures
- [x] Compare with simply repeating last week's figure
- [x] A page with the tanks, the estimate and the score
- [x] Updates itself every day when there is a new clear image or official figure

## 11. Side project: energy ships
- [x] Live map of tankers in the northern Baltic
- [x] Tankers a day through ten straits since 2019, updated every week
- [x] Say what the signals miss, above all in the Strait of Hormuz
- [ ] Tankers through the Great Belt (needs the Danish Maritime Authority's archive, which could not be reached)
- [ ] Test whether tanker traffic helps to forecast anything

## 12. Side project: reservoirs and gas stores
- [x] Norway's reservoirs against the 20 years before, for the country and each price area
- [x] Forecast one to eight weeks ahead, scored on every week since 2018 (since 2024 with weather forecasts)
- [x] Denmark's gas stores
- [x] New figures every week
- [x] Add snow and weather forecasts to the reservoir forecast
- [x] Test satellite snow maps (no gain, left out)
- [x] Morning note with reasons for the price and the misses, and paper trading with orders saved before the auction
- [ ] Sweden's reservoirs
