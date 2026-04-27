# Sample Queries & Expected Outputs

These examples demonstrate the RAG system's end-to-end capabilities. Upload the sample documents to Google Drive, sync them, then try these queries.

---

## Setup: Upload Sample Documents

Create or upload these sample documents to a Google Drive folder:

1. **company_policy.pdf** — Company HR policies (refund, leave, code of conduct)
2. **sop_document.docx** — Standard Operating Procedures
3. **handbook.txt** — Employee handbook

---

## Query 1: Direct Policy Question

**Request:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is our company refund policy?",
    "top_k": 5
  }'
```

**Expected Response:**
```json
{
  "answer": "According to the company policy document, refunds are processed within 14 business days of the return request. Customers must provide proof of purchase and the item must be in its original condition. Digital products are non-refundable after 7 days of purchase.",
  "sources": ["company_policy.pdf"],
  "confidence": 0.9,
  "chunks_used": 3
}
```

---

## Query 2: Cross-Document Question

**Request:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the steps for onboarding a new employee?",
    "top_k": 5
  }'
```

**Expected Response:**
```json
{
  "answer": "The onboarding process involves several steps as outlined in the SOP and handbook: 1) Complete HR paperwork (handbook.txt), 2) IT setup and access provisioning (sop_document.docx), 3) Team introduction meeting, 4) 30-day training program with assigned mentor.",
  "sources": ["sop_document.docx", "handbook.txt"],
  "confidence": 0.85,
  "chunks_used": 4
}
```

---

## Query 3: Filtered Search

**Request:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the leave policy?",
    "top_k": 3,
    "filter_files": ["company_policy.pdf"]
  }'
```

**Expected Response:**
```json
{
  "answer": "Based on the company policy: Employees are entitled to 20 days of paid leave per year, plus 10 sick days. Leave requests must be submitted at least 2 weeks in advance through the HR portal. Unused leave can be carried forward up to 5 days.",
  "sources": ["company_policy.pdf"],
  "confidence": 0.9,
  "chunks_used": 2
}
```

---

## Query 4: Out-of-Scope Question

**Request:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the capital of France?",
    "top_k": 5
  }'
```

**Expected Response:**
```json
{
  "answer": "I don't have enough information in the available documents to answer this question. The synced documents contain company policies and procedures, not general knowledge.",
  "sources": [],
  "confidence": 0.1,
  "chunks_used": 0
}
```

---

## Sync Example

**Request:**
```bash
curl -X POST http://localhost:8000/sync-drive \
  -H "Content-Type: application/json" \
  -d '{
    "folder_id": "YOUR_FOLDER_ID"
  }'
```

**Expected Response:**
```json
{
  "status": "completed",
  "documents_synced": 3,
  "documents_skipped": 0,
  "total_chunks": 47,
  "documents": [
    {"file_name": "company_policy.pdf", "file_id": "abc123", "chunks_created": 18, "text_length": 12450},
    {"file_name": "sop_document.docx", "file_id": "def456", "chunks_created": 15, "text_length": 9800},
    {"file_name": "handbook.txt", "file_id": "ghi789", "chunks_created": 14, "text_length": 8200}
  ]
}
```

---

## Incremental Sync (Re-sync)

When re-syncing after modifying only `company_policy.pdf`:

```json
{
  "status": "completed",
  "documents_synced": 1,
  "documents_skipped": 2,
  "total_chunks": 19,
  "documents": [
    {"file_name": "company_policy.pdf", "file_id": "abc123", "chunks_created": 19, "text_length": 13200}
  ]
}
```

---

## List Documents

**Request:**
```bash
curl http://localhost:8000/documents
```

**Expected Response:**
```json
{
  "total": 3,
  "documents": [
    {
      "file_id": "abc123",
      "file_name": "company_policy.pdf",
      "mime_type": "application/pdf",
      "modified_time": "2025-04-20T10:30:00.000Z",
      "sync_status": "synced",
      "chunk_count": 18
    }
  ]
}
```
