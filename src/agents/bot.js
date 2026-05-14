import { llm } from "../config/model.js";
import { tool } from "@langchain/core/tools";
import { z } from "zod";
import { createReactAgent } from "@langchain/langgraph/prebuilt";
import { MemorySaver } from "@langchain/langgraph";

// 1. Hamara fake Weather Tool
const weatherTool = tool(
  async ({ city }) => {
    if (city.toLowerCase() === "mumbai")
      return "It's 30°C and raining heavily in Mumbai.";
    if (city.toLowerCase() === "delhi")
      return "It's 40°C and very hot in Delhi.";
    return `It is 25°C and pleasant in ${city}.`;
  },
  {
    name: "get_weather",
    description: "Get the current weather for a specific city.",
    schema: z.object({
      city: z.string().describe("The name of the city"),
    }),
  },
);

const tools = [weatherTool];
const memory = new MemorySaver();

// 3. Agent create karte waqt 'messageModifier' add karein
export const agent = createReactAgent({
  llm: llm,
  tools: tools,
  checkpointSaver: memory,

  // YEH NAYI LINE HAI: Agent ko uski power yaad dilane ke liye
  messageModifier:
    "You are a highly intelligent and helpful AI assistant. Answer all general knowledge questions correctly. ONLY use the weather tool if the user explicitly asks about the weather. For everything else, use your internal knowledge.",
});
