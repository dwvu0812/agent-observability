# Schema — seed data → real Cotopaxi data

## Products (`products-30.json` → each repo's `data/products.json`)

| Field | Old (seed) | New (real Cotopaxi) |
|---|---|---|
| `id` | `"P001"` (invented) | Real Shopify product ID as a string, e.g. `"7919991488573"` |
| `name` | Invented name | Real product title |
| `handle` | — (new) | Real Shopify handle, e.g. `"tasra-26l-travel-pack-del-dia"` |
| `price` | Invented | Lowest variant price, real USD |
| `compare_at_price` | Invented or null | First variant's compare-at price (float or null; uniform across variants for all 30 products, so it equals the lowest) |
| `category` | Invented | Real `product_type` (Equipment / Outerwear / Apparel …) |
| `description` | Invented | Real `body_html` stripped to plain text |
| `variants` | Invented sizes/colours | Real variant titles (e.g. `"Del Día / S"`) |
| `options` | — (new) | Distinct real option values (colours, sizes) |
| `stock` (int) | **REMOVED** | Shopify's public catalog does not publish inventory counts — do not invent quantities |
| `in_stock` (bool) | — (new) | `true` if any variant has `available: true` |
| `image_url` | — (new) | First real product image URL (cdn.shopify.com) |
| `shopify_url` | — (new) | `https://www.cotopaxi.com/products/<handle>` |
| `vendor` | — (new) | `"Cotopaxi"` |

Shop block: `{"name": "Cotopaxi", "currency": "USD",
"website": "https://www.cotopaxi.com",
"returns_portal": "https://returns.cotopaxi.com"}`.
There is no invented support email: warranty contact is
`llamas@cotopaxi.com` (from the real warranty page); general contact is the
site's contact form / chat, and returns start at `returns.cotopaxi.com`.

## Orders (`orders-test.json` → each repo's `data/orders.json`)

Same shape as before, plus:

- Every order has `"test_order": true`, and the file has a top-level
  `"note"` stating these are TEST orders only.
- Items reference real Cotopaxi product IDs, real names, real prices;
  `total` is recomputed from the real prices.
- IDs, statuses, dates, customers, carriers and tracking numbers are
  unchanged from the seed (fictional demo values), so order #1002 is still
  shipped via FedEx, tracking 784512369014, ETA 2026-11-28 — but its items
  are now Tasra 26L Travel Pack ($123.75) + Cotopaxi Camera Shoulder Bag
  ($37.50) = **$161.25** (was $208.98 with seed items).

## KB docs (`kb/*.md` → each repo's `docs/`)

- `products.md` — the 14 real products with prices, stock status, options.
- `returns.md` — real Cotopaxi returns policy (60 days, $6 fee, in-store
  avoids the fee, international 60 days at own cost, final sale excluded,
  refund timing 1–7 days / up to 10 business days to show).
- `shipping.md` — real Cotopaxi shipping (free economy over $99, 1–2 day
  processing, ships from Salt Lake City UT, methods: Free Standard 2–6
  business days, 3-Day 1–3, 2-Day 1–2, Overnight 1st business day).
- `warranty.md` — real Guaranteed for Good lifetime manufacturing-defect
  warranty, exclusions, repair options, claims via llamas@cotopaxi.com.
- `faq.md` — Q&A built only from the verified facts above.
