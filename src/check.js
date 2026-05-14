import "dotenv/config";

async function checkModels() {
  const apiKey = process.env.GOOGLE_API_KEY;
  const url = `https://generativelanguage.googleapis.com/v1beta/models?key=${apiKey}`;

  console.log("Checking Google API Key...\n");

  try {
    const response = await fetch(url);
    const data = await response.json();

    if (data.error) {
      console.log("❌ ERROR:", data.error.message);
    } else {
      console.log("✅ SUCCESS! Aapki key par yeh models available hain:\n");
      data.models.forEach((m) => console.log("-", m.name));
    }
  } catch (error) {
    console.log("Network error:", error);
  }
}

checkModels();
