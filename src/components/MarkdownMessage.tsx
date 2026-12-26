import { isValidElement, useState, type ReactNode } from "react";
import Markdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { open } from "@tauri-apps/plugin-shell";

interface Props {
  content: string;
}

function extractText(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") {
    return String(node);
  }
  if (Array.isArray(node)) {
    return node.map(extractText).join("");
  }
  if (isValidElement<{ children?: ReactNode }>(node)) {
    return extractText(node.props.children);
  }
  return "";
}

function CodeBlockPre({ children }: { children?: ReactNode }) {
  const [copied, setCopied] = useState(false);

  const codeNode = Array.isArray(children) ? children[0] : children;
  let lang = "";
  if (isValidElement<{ className?: string; children?: ReactNode }>(codeNode)) {
    const cls = codeNode.props.className ?? "";
    const match = /language-([\w+-]+)/.exec(cls);
    if (match) lang = match[1];
  }

  const rawCode = extractText(children).replace(/\n$/, "");

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(rawCode);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard unavailable
    }
  }

  return (
    <div className="md-code-block">
      <div className="md-code-header">
        <span className="md-code-lang">{lang || "code"}</span>
        <button type="button" className="md-code-copy" onClick={handleCopy}>
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre>{children}</pre>
    </div>
  );
}

const markdownComponents: Components = {
  pre({ children }) {
    return <CodeBlockPre>{children}</CodeBlockPre>;
  },
  table({ children }) {
    return (
      <div className="md-table-wrap">
        <table>{children}</table>
      </div>
    );
  },
  a({ href, children }) {
    return (
      <a
        href={href}
        onClick={async (e) => {
          e.preventDefault();
          if (!href) return;
          try {
            await open(href);
          } catch {
            window.open(href, "_blank", "noopener,noreferrer");
          }
        }}
      >
        {children}
      </a>
    );
  },
};

export function MarkdownMessage({ content }: Props) {
  return (
    <div className="markdown-body">
      <Markdown remarkPlugins={[remarkGfm]} components={markdownComponents}>
        {content}
      </Markdown>
    </div>
  );
}
