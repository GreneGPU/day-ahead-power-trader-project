-- Everything the chat may read is in the public schema. Its own bookkeeping is in app, which the reader cannot see.
create table if not exists prices (
    time timestamptz primary key,
    day date not null,
    forecast real,
    low real,
    high real,
    price real,
    live boolean not null
);
create index if not exists prices_day on prices (day);
comment on table prices is 'One row per quarter-hour, western Denmark (DK1), EUR/MWh. live: the forecast was published before the auction (from 2026-12-24). Otherwise it was worked out afterwards by a model trained on earlier prices only. low and high are the likely range (8 of 10 prices should land inside), only for live rows. price is empty until the auction result is out.';

create or replace view days as
select day, bool_and(live) as live, avg(forecast)::real as forecast, avg(price)::real as price,
       avg(abs(forecast - price))::real as miss, min(price) as lowest_price, max(price) as highest_price,
       avg(abs(price_day_before - price))::real as miss_day_before
from (select now.*, before.price as price_day_before from prices now left join prices before on before.time = now.time - interval '24 hours') both_days
group by day;
comment on view days is 'One row per Danish delivery day, EUR/MWh. forecast and price are the day''s averages. miss is the average distance between forecast and price per quarter-hour. miss_day_before is the same distance for the simplest guess, the price at the same time the day before: compare the two only over days that have both.';

create table if not exists notes (
    day date primary key,
    forecast real, day_before real,
    wind_denmark real, wind_abroad real, sun real, temperature real, gas real, weekday real, other real,
    if_weaker_wind real, if_stronger_wind real
);
comment on table notes is 'The morning note for each delivery day, EUR/MWh. day_before is the average price of the day before. wind_denmark to other are what each reason adds to the price forecast against the day before, not amounts of wind or sun: wind_denmark +20 means the wind changes in a way that raises the price by 20, which is LESS wind, and -20 means more wind. if_weaker_wind and if_stronger_wind are the forecast with a quarter less or more Danish wind.';

create table if not exists strategies (name text primary key, description text not null, in_use boolean not null);
comment on table strategies is 'The paper trading strategies. in_use: one of those trading together now.';

create table if not exists results (day date, strategy text, profit_dkk real not null, primary key (day, strategy));
comment on table results is 'Paper profit in DKK of each strategy alone, per day since 2026-01-01, for a battery of 25 MW and 100 MWh. Mostly worked out afterwards.';

create table if not exists paper_trading (day date primary key, profit_dkk real not null, live boolean not null);
comment on table paper_trading is 'Paper profit in DKK per day of the strategies in use, traded together. This is the result shown on the site. live: the orders were saved before the auction. The other days were worked out afterwards.';

create table if not exists orders (time timestamptz, day date not null, strategy text, mw real not null, primary key (time, strategy));
comment on table orders is 'Orders saved before each auction since 2026-12-25, in MW. Positive sells, negative buys. Strategy ''In use'' is what the paper battery really did.';

create table if not exists documents (
    id text primary key,
    title text not null,
    url text not null,
    day date,
    body text not null,
    words tsvector generated always as (setweight(to_tsvector('english', title), 'A') || to_tsvector('english', body)) stored
);
create index if not exists documents_words on documents using gin (words);
comment on table documents is 'Text for the search. Use search_notes instead of reading this table.';

create schema if not exists app;
create table if not exists app.usage (day date primary key, questions integer not null);
-- visitor is a code made from the address and the day. It cannot be turned back into the address, and is deleted the next day.
create table if not exists app.visitors (day date, visitor text, questions integer not null, primary key (day, visitor));
-- Until when a question from this visitor is being answered. One at a time, also from several tabs.
alter table app.visitors add column if not exists busy_until timestamptz;
-- What the model has cost, in DKK. See spending.py.
create table if not exists app.spending (month date primary key, dkk double precision not null);
create table if not exists app.indexed (id text primary key);
create table if not exists app.loaded (once boolean primary key default true, at timestamptz not null);
