import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import HomePage from "@/app/page";

const sampleResponse = {
  answer: "You accrue 20 days of annual leave per year.",
  citations: [
    {
      chunk_id: "annual-leave#000",
      doc_title: "Annual Leave",
      version: 1,
      effective_date: "2024-01-01",
      section: "1. Accrual",
      page: null,
    },
  ],
  status: "answered" as const,
  clarify_question: null,
};

function mockFetchOnce(payload: unknown, ok = true, status = 200) {
  const fetchMock = vi.fn().mockResolvedValue({
    ok,
    status,
    json: async () => payload,
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("HomePage chat", () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.unstubAllGlobals();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("shows empty state suggestions before any question", () => {
    render(<HomePage />);
    expect(screen.getByRole("heading", { name: "Ask a policy question" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Annual leave" })).toBeInTheDocument();
    expect(screen.getByPlaceholderText(/Ask a question/)).toBeInTheDocument();
  });

  it("sends question + history and renders answer with citations", async () => {
    let resolveFetch: (value: unknown) => void = () => {};
    const fetchMock = vi.fn().mockReturnValue(
      new Promise((resolve) => {
        resolveFetch = resolve;
      }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const user = userEvent.setup();
    render(<HomePage />);

    const input = screen.getByPlaceholderText(/Ask a question/);
    await user.type(input, "How many annual leave days do I accrue?{Enter}");

    expect(await screen.findByText("Searching policies…")).toBeInTheDocument();

    resolveFetch({
      ok: true,
      status: 200,
      json: async () => sampleResponse,
    });

    expect(await screen.findByText(sampleResponse.answer)).toBeInTheDocument();
    expect(screen.getByText("Answered")).toBeInTheDocument();
    expect(screen.getByText("Annual Leave")).toBeInTheDocument();
    expect(screen.getByText(/v1 · 2024-01-01 · 1\. Accrual/)).toBeInTheDocument();

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/chat");
    const body = JSON.parse(String(init.body)) as {
      question: string;
      history: { content: string }[];
    };
    expect(body.question).toBe("How many annual leave days do I accrue?");
    expect(body.history).toEqual([]);
  });

  it("renders refusal status without citations", async () => {
    mockFetchOnce({
      answer: "I don't have that information in the current policies",
      citations: [],
      status: "refused",
      clarify_question: null,
    });
    const user = userEvent.setup();
    render(<HomePage />);

    await user.type(
      screen.getByPlaceholderText(/Ask a question/),
      "What is the CEO's salary?{Enter}",
    );

    expect(await screen.findByText("Not in the policies")).toBeInTheDocument();
    expect(
      screen.getByText("I don't have that information in the current policies"),
    ).toBeInTheDocument();
    expect(screen.queryByText("Sources")).not.toBeInTheDocument();
  });

  it("renders clarify prompt from the API", async () => {
    mockFetchOnce({
      answer: null,
      citations: [],
      status: "clarify",
      clarify_question: "Which policy do you mean: Remote Work or Travel?",
    });
    const user = userEvent.setup();
    render(<HomePage />);

    await user.type(
      screen.getByPlaceholderText(/Ask a question/),
      "How many days am I allowed?{Enter}",
    );

    expect(await screen.findByText("Needs clarification")).toBeInTheDocument();
    expect(
      screen.getByText("Which policy do you mean: Remote Work or Travel?"),
    ).toBeInTheDocument();
  });

  it("surfaces API error detail", async () => {
    mockFetchOnce({ detail: "The demo is paused for maintenance." }, false, 503);
    const user = userEvent.setup();
    render(<HomePage />);

    await user.type(screen.getByPlaceholderText(/Ask a question/), "hello{Enter}");

    const messages = await screen.findAllByText("The demo is paused for maintenance.");
    expect(messages.length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByRole("alert").length).toBeGreaterThanOrEqual(1);
  });

  it("persists turns to localStorage and restores them", async () => {
    mockFetchOnce(sampleResponse);
    const user = userEvent.setup();
    const { unmount } = render(<HomePage />);

    await user.type(
      screen.getByPlaceholderText(/Ask a question/),
      "How many annual leave days do I accrue?{Enter}",
    );
    await screen.findByText(sampleResponse.answer);

    const stored = window.localStorage.getItem("policy-qa-history-v1");
    expect(stored).toBeTruthy();
    const turns = JSON.parse(String(stored)) as { role: string; question?: string }[];
    expect(turns.some((t) => t.role === "user")).toBe(true);
    expect(turns.some((t) => t.role === "assistant")).toBe(true);

    unmount();
    render(<HomePage />);
    expect(await screen.findByText(sampleResponse.answer)).toBeInTheDocument();
  });

  it("clears chat history", async () => {
    mockFetchOnce(sampleResponse);
    const user = userEvent.setup();
    render(<HomePage />);

    await user.type(
      screen.getByPlaceholderText(/Ask a question/),
      "How many annual leave days do I accrue?{Enter}",
    );
    await screen.findByText(sampleResponse.answer);

    await user.click(screen.getByRole("button", { name: "Clear chat" }));
    expect(screen.getByRole("heading", { name: "Ask a policy question" })).toBeInTheDocument();
    expect(window.localStorage.getItem("policy-qa-history-v1")).toBe("[]");
  });
});
