import { agent } from "./agents/bot.js";
import readline from "readline";

// Terminal mein user se live input lene ke liye 'readline' interface setup karte hain
const rl = readline.createInterface({
  input: process.stdin,
  output: process.stdout,
});

// Chat session ke liye ek single memory thread ID
const config = { configurable: { thread_id: "live_interactive_session_001" } };

console.log("==================================================");
console.log(
  "🤖 LangBot Start Ho Gaya Hai! (Chat band karne ke liye 'exit' type karein)",
);
console.log("==================================================\n");

// Ek function banate hain jo loop mein chalega
function askQuestion() {
  rl.question("Aap: ", async (userInput) => {
    // Agar user 'exit' type karta hai, toh program band ho jayega
    if (userInput.toLowerCase() === "exit") {
      console.log("Bot: Bye! Aapse baat karke achha laga.");
      rl.close();
      return;
    }

    try {
      // Agent ko user ka dynamic text bhejein
      const response = await agent.invoke(
        {
          messages: [{ role: "user", content: userInput }],
        },
        config,
      );

      // Final response nikal kar print karein
      const finalMessage = response.messages[response.messages.length - 1];
      console.log("\nBot:", finalMessage.content, "\n");
    } catch (error) {
      console.log("\nBot: Oops, API call mein kuch error aa gaya.\n");
      console.error(error);
    }

    // Agent ka jawab aane ke baad, function khud ko wapas call karega naye sawal ke liye
    askQuestion();
  });
}

// Pehli baar chat loop start karne ke liye
askQuestion();
