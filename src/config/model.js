import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import "dotenv/config";

export const llm = new ChatGoogleGenerativeAI({
  model: "gemini-2.5-flash", // Yahan humne aapki list ka naya model daal diya hai
  temperature: 0.5,
});
