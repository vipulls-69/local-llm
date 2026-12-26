import { useMemo, useState } from "react";
import type { SavedNote, TodoItem } from "../types";

interface Props {
  isOpen: boolean;
  tasks: TodoItem[];
  notes: SavedNote[];
  onClose: () => void;
  onAddTask: (task: string, category: string) => void;
  onToggleTask: (id: number) => void;
  onDeleteTask: (id: number) => void;
  onClearCompleted: () => void;
  onAddNote: (content: string) => void;
  onDeleteNote: (id: number) => void;
}

const AISLE_OPTIONS = [
  "Auto-sort aisle",
  "Produce",
  "Dairy & Eggs",
  "Protein & Legumes",
  "Pantry & Spices",
  "Bakery & Frozen",
  "Household & Errands",
  "Packing & Travel",
];

export function ListsNotesDrawer({
  isOpen,
  tasks,
  notes,
  onClose,
  onAddTask,
  onToggleTask,
  onDeleteTask,
  onClearCompleted,
  onAddNote,
  onDeleteNote,
}: Props) {
  const [tab, setTab] = useState<"lists" | "notes">("lists");
  const [newTask, setNewTask] = useState("");
  const [category, setCategory] = useState("Auto-sort aisle");
  const [newNote, setNewNote] = useState("");

  const groupedTasks = useMemo(() => {
    const groups = new Map<string, TodoItem[]>();
    for (const item of tasks) {
      const key = item.category || "General & Errands";
      const arr = groups.get(key) ?? [];
      arr.push(item);
      groups.set(key, arr);
    }
    return Array.from(groups.entries());
  }, [tasks]);

  if (!isOpen) return null;

  const hasCompleted = tasks.some((t) => t.completed);

  function submitTask(e: React.FormEvent) {
    e.preventDefault();
    if (!newTask.trim()) return;
    const catArg = category === "Auto-sort aisle" ? "general" : category;
    onAddTask(newTask.trim(), catArg);
    setNewTask("");
  }

  function submitNote(e: React.FormEvent) {
    e.preventDefault();
    if (!newNote.trim()) return;
    onAddNote(newNote.trim());
    setNewNote("");
  }

  return (
    <aside className="lists-drawer" aria-label="Lists and saved notes">
      <div className="drawer-header">
        <div className="drawer-tabs">
          <button
            type="button"
            className={`drawer-tab ${tab === "lists" ? "active" : ""}`}
            onClick={() => setTab("lists")}
          >
            Groceries &amp; Lists ({tasks.filter((t) => !t.completed).length})
          </button>
          <button
            type="button"
            className={`drawer-tab ${tab === "notes" ? "active" : ""}`}
            onClick={() => setTab("notes")}
          >
            Notes ({notes.length})
          </button>
        </div>
        <button type="button" className="icon-btn" onClick={onClose} title="Close panel">
          ✕
        </button>
      </div>

      {tab === "lists" ? (
        <div className="drawer-body">
          <form className="drawer-add-form" onSubmit={submitTask}>
            <input
              type="text"
              placeholder="Add item (e.g., cilantro, milk, batteries)..."
              value={newTask}
              onChange={(e) => setNewTask(e.target.value)}
            />
            <div className="drawer-form-row">
              <select value={category} onChange={(e) => setCategory(e.target.value)}>
                {AISLE_OPTIONS.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
              <button type="submit" className="btn-primary btn-sm" disabled={!newTask.trim()}>
                Add
              </button>
            </div>
          </form>

          {hasCompleted && (
            <div className="drawer-toolbar">
              <button type="button" className="btn-link" onClick={onClearCompleted}>
                Clear checked items
              </button>
            </div>
          )}

          <div className="drawer-scroll">
            {groupedTasks.length === 0 ? (
              <p className="drawer-empty">
                Ask in chat to turn meal ideas into an aisle-grouped shopping list or build a
                packing/moving checklist — items show up here automatically.
              </p>
            ) : (
              groupedTasks.map(([groupName, groupItems]) => (
                <div key={groupName} className="aisle-group">
                  <div className="aisle-header">{groupName}</div>
                  {groupItems.map((item) => (
                    <div
                      key={item.id}
                      className={`checklist-row ${item.completed ? "checked" : ""}`}
                    >
                      <label className="checklist-label">
                        <input
                          type="checkbox"
                          checked={item.completed}
                          onChange={() => onToggleTask(item.id)}
                        />
                        <span>{item.task}</span>
                      </label>
                      <button
                        type="button"
                        className="icon-btn icon-btn-danger"
                        onClick={() => onDeleteTask(item.id)}
                        title="Remove item"
                      >
                        ×
                      </button>
                    </div>
                  ))}
                </div>
              ))
            )}
          </div>
        </div>
      ) : (
        <div className="drawer-body">
          <form className="drawer-add-form" onSubmit={submitNote}>
            <textarea
              rows={2}
              placeholder="Save a quick household note, wifi code, or reminder..."
              value={newNote}
              onChange={(e) => setNewNote(e.target.value)}
            />
            <button type="submit" className="btn-primary btn-sm" disabled={!newNote.trim()}>
              Save Note
            </button>
          </form>

          <div className="drawer-scroll">
            {notes.length === 0 ? (
              <p className="drawer-empty">
                Tell the assistant &ldquo;Remember that...&rdquo; in chat or jot notes here. Everything
                stays stored privately on your computer.
              </p>
            ) : (
              notes.map((n) => (
                <div key={n.id} className="note-card">
                  <div className="note-content">{n.content}</div>
                  <div className="note-footer">
                    <span>{n.saved_at}</span>
                    <button
                      type="button"
                      className="btn-link"
                      onClick={() => onDeleteNote(n.id)}
                    >
                      Delete
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </aside>
  );
}
