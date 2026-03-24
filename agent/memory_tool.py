import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from config.settings import (
    MEMORY_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    TOP_K_RESULTS,
    TODO_STATUSES,
    VALID_STATUSES
)

# ── Initialize models and DB connection ──────────────
# These are module-level — loaded ONCE when file is imported.
# Loading an embedding model takes ~2 seconds.

print("🧠 Loading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL)

# PersistentClient means data is saved to disk at MEMORY_PATH.
# Every run of the agent connects to the SAME database.
# This is what gives us memory across sessions.
client = chromadb.PersistentClient(
    path=MEMORY_PATH,
    settings=Settings(anonymized_telemetry=False)  # No usage data sent to Chroma
)


def initialize_memory():
    """Connect to or create the Chroma collection.
    
    A collection is like a table in a normal database.
    get_or_create means:
      - First run → creates fresh collection
      - Every run after → connects to existing one
    This is safe to call every time the agent starts.
    """
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}  # Use cosine similarity for search
    )
    print(f"✅ Memory initialized. {collection.count()} emails in memory.")
    return collection


def is_email_new(collection, email_id):
    """Check if we've seen this email before.
    
    Gmail gives every email a unique ID.
    We use that as our Chroma document ID.
    
    If Chroma already has this ID → we've seen it → not new.
    If Chroma doesn't have it → first time seeing it → new.
    
    This is our deduplication check.
    """
    result = collection.get(ids=[email_id])
    # result["ids"] is a list — if empty, email doesn't exist
    return len(result["ids"]) == 0


def store_email(collection, email):
    """Embed and store a new email in Chroma.
    
    Three things stored together:
    1. ID       → Gmail's unique message ID (our dedup key)
    2. Vector   → embedding of subject + body (for search)
    3. Metadata → all email fields + status (for retrieval)
    
    Why embed subject + body combined?
    Subject alone misses context.
    Body alone misses the topic signal.
    Together they give the best semantic representation.
    """

    # Combine subject and body for richer embedding
    text_to_embed = f"{email['subject']} {email['body']}"

    # Convert text to vector
    # .tolist() converts numpy array to plain Python list
    # Chroma requires plain Python lists, not numpy arrays
    vector = embedder.encode(text_to_embed).tolist()

    # Chroma metadata values must be strings, ints, floats, or bools.
    # No nested objects. No lists. Keep it flat.
    collection.add(
        ids=[email["id"]],
        embeddings=[vector],
        metadatas=[{
            "sender":   email["sender"],
            "subject":  email["subject"],
            "date":     email["date"],
            "body":     email["body"][:500],  # Cap at 500 chars
            "status":   "pending"             # Everything starts as pending
        }]
    )


def get_pending_todos(collection):
    """Retrieve all emails with a TODO status.
    
    We use Chroma's where filter — this is metadata filtering,
    NOT semantic search. We want ALL pending items,
    not just the ones similar to some query.
    
    Why not semantic search here?
    Because "find everything pending" is not a similarity
    question — it's a filter question. Use the right tool
    for the right job.

    Chroma's $in operator checks if status is in our TODO_STATUSES list.
    As we add new statuses to settings.py, this query
    automatically includes them — no code change needed.
    """
    results = collection.get(
        where={"status": {"$in": TODO_STATUSES}}
    )

    if not results["ids"]:
        return []

    # Reconstruct list of email dicts from Chroma results
    todos = []
    for i, email_id in enumerate(results["ids"]):
        meta = results["metadatas"][i]
        todos.append({
            "id":      email_id,
            "sender":  meta["sender"],
            "subject": meta["subject"],
            "date":    meta["date"],
            "body":    meta["body"],
            "status":  meta["status"]
        })

    return todos


def search_emails(collection, query, top_k=TOP_K_RESULTS):
    """Semantic search — find emails similar to a query.
    
    This is what powers the chat memory.
    When you ask anything, we:
    1. Embed your question
    2. Find emails with similar vectors
    3. Return them regardless of status
    
    Status is intentionally ignored here.
    Even "done" emails are searchable.
    You might ask "what was that report about?"
    even after marking it done.
    """

    # Embed the search query using same model as storage
    # CRITICAL: must use same model for both storing and searching.
    # Different models produce incompatible vector spaces.
    query_vector = embedder.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),  # Can't fetch more than what exists
        include=["metadatas", "distances"]          # distances = similarity scores
    )

    if not results["ids"][0]:
        return []

    emails = []
    for i, email_id in enumerate(results["ids"][0]):
        meta = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        # Cosine distance → similarity score
        # distance 0.0 = identical, 2.0 = completely opposite
        # We convert to a 0-1 similarity score for readability
        similarity = round(1 - (distance / 2), 2)

        emails.append({
            "id":         email_id,
            "sender":     meta["sender"],
            "subject":    meta["subject"],
            "date":       meta["date"],
            "body":       meta["body"],
            "status":     meta["status"],
            "similarity": similarity       # How relevant is this result
        })

    return emails


def update_status(collection, email_id, new_status):
    """Update the status of a stored email.
    
    Chroma doesn't support partial metadata updates.
    The only way to change one field is:
    1. Get the existing document
    2. Delete it
    3. Re-insert with updated metadata
    
    We keep the same ID and same vector.
    Only metadata changes.
    """

    # Validate status before doing anything
    if new_status not in VALID_STATUSES:
        return False, f"Invalid status. Choose from: {VALID_STATUSES}"

    # Get existing document
    existing = collection.get(
        ids=[email_id],
        include=["embeddings", "metadatas"]
    )

    if not existing["ids"]:
        return False, f"Email ID {email_id} not found in memory."

    # Extract existing data
    old_meta   = existing["metadatas"][0]
    old_vector = existing["embeddings"][0]

    # Delete old entry
    collection.delete(ids=[email_id])

    # Re-insert with updated status, everything else unchanged
    updated_meta = {**old_meta, "status": new_status}

    collection.add(
        ids=[email_id],
        embeddings=[old_vector],
        metadatas=[updated_meta]
    )

    return True, f"Status updated to '{new_status}'"