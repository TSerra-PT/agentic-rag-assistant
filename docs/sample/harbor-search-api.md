# Harbor Search API

## Authentication

Clients authenticate to the Harbor search API with a Bearer token issued by the Harbor console. A key can read only the collections named in its allow claim.

## Rate limits

The Harbor search API rate limit is 60 requests per minute per API key, with a burst of 10.

## Query parameters

The search endpoint is GET /v1/search. The limit parameter accepts at most 50 and defaults to 10. Each result includes a passage_id and a score.
