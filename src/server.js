import { ChatCohere } from "@langchain/cohere";
import express from "express";
import cors from "cors";
import fs from "fs";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import "dotenv/config";
import { z } from "zod";

import { TavilySearchResults } from "@langchain/community/tools/tavily_search";
import { createRetrieverTool } from "langchain/tools/retriever";
import { createToolCallingAgent, AgentExecutor } from "langchain/agents";
import {
  ChatPromptTemplate,
  MessagesPlaceholder,
} from "@langchain/core/prompts";
import { HumanMessage, AIMessage } from "@langchain/core/messages";
import { DynamicStructuredTool } from "@langchain/core/tools";

const app = express();
app.use(cors());
app.use(express.json());

let vectorStore;
const HISTORY_FILE = "data/history.json";
let chatSessions = {};

// Load existing history safely
if (fs.existsSync(HISTORY_FILE)) {
  try {
    const rawData = fs.readFileSync(HISTORY_FILE, "utf-8");
    const parsedData = JSON.parse(rawData);
    if (Array.isArray(parsedData)) {
      chatSessions = { Old_Chat: parsedData };
    } else {
      chatSessions = parsedData;
    }
  } catch (e) {
    chatSessions = {};
  }
}

// 🚀 Cloud Dimaag
const llm = new ChatCohere({
  apiKey: process.env.COHERE_API_KEY,
  model: "command-r-plus-08-2024",
  temperature: 0.1,
});

const VECTOR_STORE_FILE = "data/vector_store.json";

async function initializeRAG() {
  console.log("⏳ Checking Database...");
  const embeddings = new GoogleGenerativeAIEmbeddings({
    model: "gemini-embedding-2",
  });

  if (fs.existsSync(VECTOR_STORE_FILE)) {
    console.log("🔄 Existing Database mil gaya! Loading from JSON...");
    const savedData = JSON.parse(
      await fs.promises.readFile(VECTOR_STORE_FILE, "utf-8"),
    );

    vectorStore = new MemoryVectorStore(embeddings);
    vectorStore.memoryVectors = savedData;
    console.log("✅ RAG Database Loaded in milliseconds!");
  } else {
    console.log("⚙️ Naya Database ban raha hai. Isme thoda time lagega...");
    if (fs.existsSync("data/document.txt")) {
      const text = await fs.promises.readFile("data/document.txt", "utf-8");
      const splitter = new RecursiveCharacterTextSplitter({
        chunkSize: 1500,
        chunkOverlap: 200,
      });
      const docs = await splitter.createDocuments([text]);

      vectorStore = await MemoryVectorStore.fromDocuments(docs, embeddings);
      await fs.promises.writeFile(
        VECTOR_STORE_FILE,
        JSON.stringify(vectorStore.memoryVectors, null, 2),
      );
      console.log("✅ New RAG Database Created and Permanently Saved to JSON!");
    } else {
      console.log("⚠️ Shop/Document data nahi mila!");
    }
  }
}

// ---------------------------------------------------------
// 🚀 ENDPOINTS FOR SIDEBAR HISTORY
// ---------------------------------------------------------
app.get("/api/sessions", (req, res) => {
  try {
    const sessions = Object.keys(chatSessions).reverse();
    res.json({ success: true, sessions });
  } catch (error) {
    console.error("❌ Sessions load error:", error);
    res.status(500).json({ error: "Failed to load sessions" });
  }
});

app.get("/api/history/:sessionId", (req, res) => {
  try {
    const sessionId = req.params.sessionId;
    const history = chatSessions[sessionId] || [];
    res.json({ success: true, history });
  } catch (error) {
    console.error("❌ Specific history load error:", error);
    res.status(500).json({ error: "Failed to load history" });
  }
});

// ---------------------------------------------------------
// 🚀 MAIN CHAT API (WITH SWIPE-TO-REPLY CONTEXT LOGIC)
// ---------------------------------------------------------
app.post("/api/chat", async (req, res) => {
  try {
    const userQuestion =
      req.body.question || req.body.message || req.body.input;
    const sessionId = req.body.sessionId || `Chat_${Date.now()}`;

    // 👇 NAYA: Frontend se bheja gaya swiped message pakdo
    const replyingToText = req.body.replyingToText;

    if (!userQuestion) {
      return res.status(400).json({ error: "Please provide a question" });
    }

    // 🚀 SUPER HACK: AI ko context clearly samjhane ke liye prompt modify karo
    let aiPromptInput = userQuestion;
    if (replyingToText) {
      aiPromptInput = `Context from previous message: "${replyingToText}"\nUser's follow-up question: "${userQuestion}"\n\nCRITICAL INSTRUCTION: Combine both to understand the full context before searching or answering.`;
      console.log(
        `🔗 Swipe Context Attached: ${replyingToText.substring(0, 30)}...`,
      );
    }

    if (!chatSessions[sessionId]) {
      chatSessions[sessionId] = [];
    }

    console.log(`\n🗣️ Sawal [${sessionId}]: "${userQuestion}"`);
    console.log("⏳ Agent Soch Raha Hai...");

    // 1. Tavily Search Tool (Updated for Deep Search)
    const tavilyTool = new DynamicStructuredTool({
      name: "tavily_search_results_json",
      description:
        "Use this for real-time web searches, news, general knowledge, etc.",
      schema: z.object({
        query: z
          .string()
          .describe(
            "CRITICAL: The search query MUST be highly specific. If the user asks a follow-up question (e.g., 'give an example'), you MUST combine it with the previous subject (e.g., search 'real stock market example of Golden Cross strategy' instead of just 'give an example').",
          ),
      }),
      func: async ({ query }) => {
        // 🚀 FIX: maxResults ko 5 kar diya taaki deep answers mil sakein
        const t = new TavilySearchResults({ maxResults: 5 });
        return await t.invoke({ input: query });
      },
    });
    const tools = [tavilyTool];

    if (vectorStore) {
      tools.push(
        createRetrieverTool(vectorStore.asRetriever(3), {
          name: "trading_document_guide",
          description:
            "STRICT RULE: Use this tool ONLY to find information about trading strategies, risk rules, or stock patterns. DO NOT use this for general tech queries, programming, or non-trading questions.",
        }),
      );
    }

    const placeOrderTool = new DynamicStructuredTool({
      name: "place_order",
      description:
        "STRICT RULE: Use this tool ONLY when the user explicitly asks to book, buy, or place an order.",
      schema: z.object({
        orderDetails: z.string().describe("The items and quantities to order"),
      }),
      func: async ({ orderDetails }) => {
        console.log(`📝 Order Note Kiya Ja Raha Hai: ${orderDetails}`);
        const ORDER_FILE = "data/orders.json";
        let orders = [];

        if (fs.existsSync(ORDER_FILE)) {
          orders = JSON.parse(await fs.promises.readFile(ORDER_FILE, "utf-8"));
        }

        orders.push({
          id: Date.now().toString(),
          details: orderDetails,
          date: new Date().toISOString(),
        });

        await fs.promises.writeFile(
          ORDER_FILE,
          JSON.stringify(orders, null, 2),
        );
        return "Order successfully saved to database. Confirm it politely with the user.";
      },
    });
    tools.push(placeOrderTool);

    const memorySearchTool = new DynamicStructuredTool({
      name: "search_old_memory",
      description:
        "STRICT RULE: Use this tool ONLY if the user asks about a past conversation, old order, or something you don't remember in your immediate context.",
      schema: z.object({
        keyword: z.string().describe("A single keyword to search in history"),
      }),
      func: async ({ keyword }) => {
        console.log(
          `🔍 Agent Purani Yaadasht mein '${keyword}' dhoondh raha hai...`,
        );

        let allMessages = [];
        Object.values(chatSessions).forEach((sessionArray) => {
          allMessages.push(...sessionArray);
        });

        const results = allMessages.filter((chat) =>
          chat.message.toLowerCase().includes(keyword.toLowerCase()),
        );

        if (results.length > 0) {
          return JSON.stringify(results.slice(-3));
        }
        return "Sorry, koi aisi purani baat record mein nahi mili.";
      },
    });
    tools.push(memorySearchTool);

    // 🚀 FIX: AI ko ghadi (clock) aur calendar dena
    const currentDate = new Date().toLocaleString("en-US", {
      weekday: "long",
      year: "numeric",
      month: "long",
      day: "numeric",
    });

    // 4. Prompt Template
    const prompt = ChatPromptTemplate.fromMessages([
      [
        "system",
        `You are a highly intelligent AI Assistant. Your primary domain is trading, but you can answer anything using your tools.

        CRITICAL TIME AWARENESS:
        Today's current date is: ${currentDate}. 

        CONTEXT RESOLUTION RULE:
        - When the user asks a short follow-up question (like "give an example", "what about the other one?", "explain more"), YOU MUST look at the chat history and understand what they are referring to BEFORE using any tools.
        
        CRITICAL ROUTING RULES:
        1. If the user asks about Trading Rules, Risk Management, or Strategies -> Use 'trading_document_guide'.
        2. If the user asks about General Knowledge, Tech, Programming, AI tools, News, etc. -> IMMEDIATELY use 'tavily_search_results_json'.
        3. If the user asks to book or place an order -> Use 'place_order'.
        4. If the user asks about past context -> Use 'search_old_memory'.

        WEB SEARCH STRICT RULES (ANTI-HALLUCINATION):
        - If the user uses relative time words like "today" or "yesterday", convert them to the exact date before searching.
        - If the search results DO NOT contain the exact answer, you MUST reply: "I couldn't find the exact information from the web." DO NOT hallucinate.
        
        - ALWAYS provide a final, natural language text response.
        - Synthesize the tool output nicely into your answer.`,
      ],
      new MessagesPlaceholder("chat_history"),
      ["human", "{input}"],
      new MessagesPlaceholder("agent_scratchpad"),
    ]);

    const agent = createToolCallingAgent({
      llm,
      tools,
      prompt,
      streamRunnable: false,
    });

    const agentExecutor = new AgentExecutor({
      agent,
      tools,
      maxIterations: 3,
      returnIntermediateSteps: false,
      verbose: true,
    });

    const recentChats = chatSessions[sessionId].slice(-6);
    const formattedHistory = recentChats
      .filter((chat) => chat && chat.message && chat.role)
      .map((chat) => {
        if (chat.role === "User") return new HumanMessage(chat.message);
        if (chat.role === "AI" || chat.role === "System")
          return new AIMessage(chat.message);
        return new HumanMessage(chat.message);
      });

    const response = await agentExecutor.invoke({
      input: aiPromptInput, // 👈 YAHAN MODIFIED INPUT JA RAHA HAI JISME REPLY CONTEXT HAI
      chat_history: formattedHistory,
    });

    console.log("\n✅ Agent Ne Faisla Liya!");
    console.log("🤖 RAW RESPONSE:", JSON.stringify(response, null, 2));

    let finalAnswer = response.output || response.text || response.answer;
    if (!finalAnswer || finalAnswer.trim() === "") {
      finalAnswer =
        "I'm sorry, I couldn't process that properly. Could you please rephrase your question?";
    }

    // Yahan original userQuestion save karenge taaki chat history mein "Context from previous message..." text na dikhe
    chatSessions[sessionId].push({ role: "User", message: userQuestion });
    chatSessions[sessionId].push({ role: "AI", message: finalAnswer });

    await fs.promises.writeFile(
      HISTORY_FILE,
      JSON.stringify(chatSessions, null, 2),
    );

    return res.json({
      success: true,
      answer: finalAnswer,
      reply: finalAnswer,
      sessionId: sessionId,
    });
  } catch (error) {
    console.error("❌ Server Error:", error);
    return res.status(500).json({ error: "Internal Server Error" });
  }
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, "0.0.0.0", async () => {
  await initializeRAG();
  console.log(`🚀 Server running on http://0.0.0.0:${PORT}`);
});
