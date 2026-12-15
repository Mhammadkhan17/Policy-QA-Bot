"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowUpIcon,
  LoaderCircleIcon,
  MessageCircleDashedIcon,
  PaperclipIcon,
  PlusIcon,
  RotateCwIcon,
} from "lucide-react";

import { Bubble, BubbleContent } from "@/components/ui/bubble";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

import {
  InputGroup,
  InputGroupAddon,
  InputGroupButton,
  InputGroupTextarea,
} from "@/components/ui/input-group";
import { Message, MessageContent } from "@/components/ui/message";
import {
  MessageScroller,
  MessageScrollerButton,
  MessageScrollerContent,
  MessageScrollerItem,
  MessageScrollerProvider,
  MessageScrollerViewport,
} from "@/components/ui/message-scroller";

type Citation = {
  chunk_id: string;
  doc_title: string;
  version: number | string | null;
  effective_date: string;
  section: string;
  page: number | null;
};

type ChatStatus = "answered" | "refused" | "clarify";

type ChatResponse = {
  answer: string | null;
  citations: Citation[];
  status: ChatStatus;
  clarify_question: string | null;
};

type HistoryItem = { content: string };

type TurnRole = "user" | "assistant";

type Turn = {
  id: string;
  role: TurnRole;
  question?: string;
  answer?: string | null;
  citations?: Citation[];
  status?: ChatStatus;
  clarify_question?: string | null;
  error?: string;
};

const STORAGE_KEY = "policy-qa-history-v1";
const MAX_TURNS = 40;
const MAX_HISTORY = 6;
const MAX_QUESTION = 500;
const HISTORY_CHARS = 400;

function loadHistory(): Turn[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((item): item is Turn => {
        if (!item || typeof item !== "object") return false;
        const turn = item as Turn;
        return (
          (turn.role === "user" || turn.role === "assistant") &&
          typeof turn.id === "string" &&
          (turn.role !== "user" || typeof turn.question === "string")
        );
      })
      .slice(-MAX_TURNS);
  } catch {
    return [];
  }
}

function saveHistory(turns: Turn[]): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(turns.slice(-MAX_TURNS)));
  } catch {
    // storage full / private mode — history is best-effort
  }
}

function toHistoryPayload(turns: Turn[]): HistoryItem[] {
  return turns
    .filter((turn) => turn.role === "user" && turn.question)
    .map((turn) => ({ content: (turn.question as string).slice(0, HISTORY_CHARS) }))
    .slice(-MAX_HISTORY);
}

function formatCitation(citation: Citation): string {
  const bits = [citation.doc_title];
  if (citation.version != null && citation.version !== "") {
    bits.push(`v${citation.version}`);
  }
  if (citation.effective_date) bits.push(citation.effective_date);
  if (citation.section) bits.push(citation.section);
  if (citation.page != null) bits.push(`p.${citation.page}`);
  return bits.join(" · ");
}

function statusLabel(status: ChatStatus): string {
  if (status === "answered") return "Answered";
  if (status === "refused") return "Not in the policies";
  return "Needs clarification";
}

async function askChat(question: string, history: HistoryItem[]): Promise<ChatResponse> {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ question, history }),
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string" && body.detail) detail = body.detail;
    } catch {
      // keep default message
    }
    throw new Error(detail);
  }

  return (await response.json()) as ChatResponse;
}

export default function HomePage() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hydrated, setHydrated] = useState(false);
  const formRef = useRef<HTMLFormElement>(null);

  useEffect(() => {
    setTurns(loadHistory());
    setHydrated(true);
  }, []);

  const historyPayload = useMemo(() => toHistoryPayload(turns), [turns]);

  const submit = useCallback(
    async (raw: string) => {
      const question = raw.trim();
      if (!question || pending) return;
      if (question.length > MAX_QUESTION) {
        setError(`Questions are limited to ${MAX_QUESTION} characters.`);
        return;
      }

      const historyForRequest = historyPayload;
      const stamp = Date.now();
      const userId = `u-${stamp}`;
      const assistantId = `a-${stamp}`;
      const userTurn: Turn = { id: userId, role: "user", question };

      setError(null);
      setInput("");
      setPending(true);
      setTurns((prev) => {
        const next = [...prev, userTurn, { id: assistantId, role: "assistant" as const }];
        saveHistory(next);
        return next;
      });

      try {
        const result = await askChat(question, historyForRequest);
        setTurns((prev) => {
          const next = prev.map((turn) =>
            turn.id === assistantId
              ? {
                  ...turn,
                  answer: result.answer,
                  citations: result.citations,
                  status: result.status,
                  clarify_question: result.clarify_question,
                }
              : turn,
          );
          saveHistory(next);
          return next;
        });
      } catch (err) {
        const message = err instanceof Error ? err.message : "Something went wrong.";
        setTurns((prev) => {
          const next = prev.map((turn) =>
            turn.id === assistantId ? { ...turn, error: message } : turn,
          );
          saveHistory(next);
          return next;
        });
        setError(message);
      } finally {
        setPending(false);
      }
    },
    [historyPayload, pending],
  );

  const clearHistory = useCallback(() => {
    setTurns([]);
    setError(null);
    saveHistory([]);
  }, []);

  const assistantTurns = turns.filter((turn) => turn.role === "assistant");
  const showEmpty = hydrated && assistantTurns.length === 0 && !pending;
  const text = input;
  const canSend = text.trim().length > 0 && !pending;

  function onSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canSend) return;
    void submit(text);
  }

  return (
    <MessageScrollerProvider autoScroll>
      <div className="flex h-dvh w-full flex-col bg-background text-foreground">
        <header className="flex shrink-0 items-center justify-between gap-4 border-b-2 border-foreground/80 px-6 py-4">
          <div className="flex items-center gap-4">
            <div className="flex h-9 w-9 items-center justify-center border-2 border-foreground bg-primary font-display text-lg font-semibold text-primary-foreground">
              P
            </div>
            <div className="flex flex-col gap-0.5">
              <h1 className="font-display text-xl font-semibold leading-none tracking-tight">
                Policy Q&A
              </h1>
              <p className="font-mono text-[0.7rem] uppercase tracking-[0.18em] text-muted-foreground">
                Meridian Labs · policy corpus · answers with citations
              </p>
            </div>
          </div>
          <Button
            variant="outline"
            size="icon"
            aria-label="Clear chat"
            onClick={clearHistory}
            disabled={turns.length === 0 || pending}
            className="border-foreground/40"
          >
            <RotateCwIcon />
          </Button>
        </header>

        <div className="min-h-0 flex-1">
          {showEmpty ? (
            <div className="flex h-full flex-col items-center justify-center gap-6 px-6 py-10 text-center">
              <MessageCircleDashedIcon className="size-10 text-muted-foreground" />
              <div className="max-w-xl space-y-2">
                <h2 className="font-display text-2xl font-semibold">Ask a policy question</h2>
                <p className="text-sm text-muted-foreground">
                  Try "How many annual leave days do I accrue?" or "What did the
                  Remote Work Policy say in 2023?" — or something the corpus does
                  not cover, to see a refusal.
                </p>
              </div>
              <div className="flex flex-wrap justify-center gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => void submit("How many annual leave days do I accrue?")}
                  className="border-foreground/30 font-mono text-xs uppercase tracking-wider"
                >
                  Annual leave
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => void submit("What did the Remote Work Policy say in 2023?")}
                  className="border-foreground/30 font-mono text-xs uppercase tracking-wider"
                >
                  Remote work in 2023
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => void submit("How many travel days am I allowed?")}
                  className="border-foreground/30 font-mono text-xs uppercase tracking-wider"
                >
                  Travel vs expenses
                </Button>
              </div>
            </div>
          ) : (
            <MessageScroller>
              <MessageScrollerViewport>
                <MessageScrollerContent className="gap-8 px-6 py-8">
                  {turns.map((turn) => {
                    if (turn.role === "user") {
                      return (
                        <MessageScrollerItem
                          key={turn.id}
                          messageId={turn.id}
                          scrollAnchor
                        >
                          <Message align="end">
                            <MessageContent>
                              <Bubble align="end" variant="default">
                                <BubbleContent className="bg-primary text-primary-foreground">
                                  {turn.question}
                                </BubbleContent>
                              </Bubble>
                            </MessageContent>
                          </Message>
                        </MessageScrollerItem>
                      );
                    }

                    if (turn.error) {
                      return (
                        <MessageScrollerItem key={turn.id} messageId={turn.id}>
                          <Message>
                            <MessageContent>
                              <Bubble variant="destructive">
                                <BubbleContent>
                                  <span className="font-mono text-[0.65rem] uppercase tracking-[0.18em]">
                                    Error
                                  </span>
                                  <p>{turn.error}</p>
                                </BubbleContent>
                              </Bubble>
                            </MessageContent>
                          </Message>
                        </MessageScrollerItem>
                      );
                    }

                    if (!turn.status && !turn.answer && pending) {
                      return (
                        <MessageScrollerItem key={turn.id} messageId={turn.id}>
                          <Message>
                            <MessageContent className="gap-3">
                              <Bubble variant="outline">
                                <BubbleContent className="flex items-center gap-2">
                                  <LoaderCircleIcon className="size-4 animate-spin" />
                                  <span className="font-mono text-xs uppercase tracking-wider">
                                    Searching policies…
                                  </span>
                                </BubbleContent>
                              </Bubble>
                            </MessageContent>
                          </Message>
                        </MessageScrollerItem>
                      );
                    }

                    const status = turn.status ?? "answered";
                    const citations = turn.citations ?? [];

                    return (
                      <MessageScrollerItem key={turn.id} messageId={turn.id}>
                        <Message>
                          <MessageContent className="gap-4">
                            <Bubble variant="outline" className="border-l-2 border-l-primary">
                              <BubbleContent>
                                <span
                                  className={`stamp ${
                                    status === "answered"
                                      ? "border-primary text-primary"
                                      : status === "refused"
                                        ? "border-destructive text-destructive"
                                        : "border-muted-foreground text-muted-foreground"
                                  }`}
                                >
                                  {statusLabel(status)}
                                </span>
                                {status === "answered" && turn.answer ? (
                                  <p className="mt-3 leading-relaxed">{turn.answer}</p>
                                ) : null}
                                {status === "refused" ? (
                                  <p className="mt-3 leading-relaxed">
                                    {turn.answer ??
                                      "I don't have that information in the current policies"}
                                  </p>
                                ) : null}
                                {status === "clarify" ? (
                                  <p className="mt-3 leading-relaxed">
                                    {turn.clarify_question ??
                                      turn.answer ??
                                      "Could you say which policy you mean?"}
                                  </p>
                                ) : null}
                              </BubbleContent>
                            </Bubble>

                            {citations.length > 0 ? (
                              <div className="flex flex-col gap-2 pl-1">
                                <span className="font-mono text-[0.65rem] uppercase tracking-[0.18em] text-muted-foreground">
                                  Sources
                                </span>
                                <div className="flex flex-col gap-2">
                                  {citations.map((citation) => (
                                    <div
                                      key={`${citation.chunk_id}:${citation.section}`}
                                      className="border border-border bg-card px-3 py-2"
                                    >
                                      <div className="flex items-baseline justify-between gap-3">
                                        <span className="font-display text-sm font-semibold">
                                          {citation.doc_title}
                                        </span>
                                        <span className="bates">¶ {citation.chunk_id}</span>
                                      </div>
                                      <div className="mt-1 font-mono text-xs text-muted-foreground">
                                        {formatCitation(citation)}
                                      </div>
                                    </div>
                                  ))}
                                </div>
                              </div>
                            ) : null}
                          </MessageContent>
                        </Message>
                      </MessageScrollerItem>
                    );
                  })}
                </MessageScrollerContent>
              </MessageScrollerViewport>
              <MessageScrollerButton />
            </MessageScroller>
          )}
        </div>

        <div className="shrink-0 border-t-2 border-foreground/80 bg-card px-6 py-4">
          <form ref={formRef} onSubmit={onSubmit} className="w-full">
            <InputGroup className="h-auto border-foreground/30 bg-background">
              <InputGroupTextarea
                value={text}
                onChange={(event) => setInput(event.target.value)}
                placeholder="Ask a question about company policies…"
                aria-label="Message"
                className="min-h-14 bg-transparent"
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    formRef.current?.requestSubmit();
                  }
                }}
                disabled={pending}
              />
              <InputGroupAddon align="block-end" className="pt-1">
                <DropdownMenu>
                  <DropdownMenuTrigger
                    render={
                      <InputGroupButton
                        aria-label="Add context"
                        type="button"
                        size="icon-sm"
                        variant="outline"
                        className="border-foreground/30"
                      />
                    }
                  >
                    <PlusIcon />
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align="start" side="top" className="w-44">
                    <DropdownMenuItem>
                      <PaperclipIcon />
                      Annual leave
                    </DropdownMenuItem>
                    <DropdownMenuItem>
                      <PaperclipIcon />
                      Remote work
                    </DropdownMenuItem>
                    <DropdownMenuItem>
                      <PaperclipIcon />
                      Travel policy
                    </DropdownMenuItem>
                  </DropdownMenuContent>
                </DropdownMenu>
                <InputGroupButton
                  type="submit"
                  variant="default"
                  size="icon-sm"
                  disabled={!canSend}
                  className="ml-auto bg-primary text-primary-foreground hover:bg-primary/90"
                >
                  <ArrowUpIcon />
                  <span className="sr-only">Send</span>
                </InputGroupButton>
              </InputGroupAddon>
            </InputGroup>
            {error ? (
              <p className="mt-2 font-mono text-xs text-destructive" role="alert">
                {error}
              </p>
            ) : null}
          </form>
        </div>
      </div>
    </MessageScrollerProvider>
  );
}
