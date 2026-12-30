# How is the website doing?

Ask your agent:

> How is the napkin math website doing?

## For the agent

Run these with the `posthog` MCP server's `execute-sql` tool, in project `548763`. They are read-only. The project is shared by several sites, so keep the `$host` filter.

Visitors and page views:

```sql
SELECT
    uniq(person_id) AS visitors,
    count() AS pageviews
FROM events
WHERE event = '$pageview'
  AND properties.$host = 'napkin-math-gpu.tusharxoxoxo.workers.dev'
  AND NOT properties.$virt_is_bot
  AND timestamp >= now() - INTERVAL 30 DAY
```

Top links:

```sql
SELECT
    properties.link AS link,
    count() AS opens
FROM events
WHERE event = 'link_opened'
  AND properties.$host = 'napkin-math-gpu.tusharxoxoxo.workers.dev'
  AND NOT properties.$virt_is_bot
  AND timestamp >= now() - INTERVAL 30 DAY
GROUP BY link
ORDER BY opens DESC
LIMIT 5
```

Answer in this form, then stop. Add days, countries or referrers only if asked.

> **Last 30 days:** X visitors, Y page views.
> **Top links:** github A, readme B, validation report C

Good to know:

- Each browser counts as one visitor. Moving between sections of the page is not a new page view.
- Browsers where the owner opened `/?me` are not counted until they open `/?me=off`. Each device needs it once.
- Ad blockers often block PostHog, so the real numbers are higher.
- If a query fails, say so. Do not report it as zero.
