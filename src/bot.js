const { Client, LocalAuth } = require('whatsapp-web.js');
const qrcode = require('qrcode-terminal');
const { exec } = require('child_process');
const fs = require('fs');
const path = require('path');
const config = require('../config/default');


// Ensure temp directory exists
if (!fs.existsSync(config.TEMP_DIR)) {
    fs.mkdirSync(config.TEMP_DIR);
}

// CURRENT BUG IN WHATSAPP WEB JS
// there is currently a bug in whatsapp web js preventing us to reach the ready event - seems like related to latest version of whatsapp web (28/1/26)

const client = new Client({
    authStrategy: new LocalAuth(),
    puppeteer: {
        headless: true,
        args: [
            '--no-sandbox',
            '--disable-setuid-sandbox',
            '--disable-dev-shm-usage',
            '--disable-accelerated-2d-canvas',
            '--no-first-run',
            '--no-zygote',
            '--disable-gpu'
        ]
    },
});

client.on('qr', (qr) => {
    console.log('QR RECEIVED', qr);
    qrcode.generate(qr, { small: true });
});

client.on('ready', () => {
    console.log('✅ Bot is Online!');
    console.log(`Listening to: "${config.SOURCE_GROUP_ID}"`);
    console.log(`Forwarding to: ${config.TARGET_GROUP_ID}`);
});

client.on('message_create', async msg => {
    try {
        if (msg.to !== config.SOURCE_GROUP_ID)
            return;

        const chat = await msg.getChat();
        console.log(`Received message in chat: "${chat.name}" (Media: ${msg.hasMedia})`);

        // FILTER: Only process media from the Kindergarten Group
        if (msg.hasMedia) {

            console.log(`Processing message: ${msg.id.id}`);

            // HUMAN JITTER: Random delay to prevent spam detection
            const delay = Math.floor(Math.random() * (config.MAX_DELAY_MS - config.MIN_DELAY_MS) + config.MIN_DELAY_MS);
            await new Promise(r => setTimeout(r, delay));

            try {
                const media = await msg.downloadMedia();

                // Generate safe filename
                const ext = media.mimetype.split('/')[1].split(';')[0]; // Handle 'image/jpeg; codecs...'
                const fileName = `temp_${Date.now()}.${ext}`;
                const filePath = path.join(config.TEMP_DIR, fileName);

                fs.writeFileSync(filePath, media.data, 'base64');

                // DYNAMIC COMMAND CONSTRUCTION
                let assetsPath, command;

                if (config.AI_METHOD === 'knn') {
                    assetsPath = config.TARGET_ASSETS_PATH_KNN;
                    command = `python3 ${config.PYTHON_SCRIPT_PATH} knn --target-file "${filePath}" --target-assets-path "${assetsPath}" --other-assets-path "${config.ASSETS_OTHER_PATH_KNN}" --n-neighbors ${config.KNN_NEIGHBORS} --tolerance ${config.KNN_TOLERANCE}`;
                    if (typeof config.KNN_HOG_UP_TOLERANCE === 'number') {
                        command += ` --hog-up-tolerance ${config.KNN_HOG_UP_TOLERANCE}`;
                    }
                } else {
                    assetsPath = config.TARGET_ASSETS_PATH_THRESHOLD;
                    command = `python3 ${config.PYTHON_SCRIPT_PATH} threshold --target-file "${filePath}" --target-assets-path "${assetsPath}" --tolerance ${config.THRESHOLD_TOLERANCE}`;
                }

                exec(command, async (error, stdout, stderr) => {
                    if (stderr) {
                        console.error(`Python stderr: ${stderr}`);
                    }

                    try {
                        // Parse JSON output from Python
                        if (error) {
                            console.error(`Exec error: ${error.message}`);
                        }
                        console.log(`Python stdout: ${stdout.trim()}`);
                        const result = JSON.parse(stdout.trim());

                        if (result.found) {
                            console.log("MATCH FOUND! Forwarding...");
                            await client.sendMessage(config.TARGET_GROUP_ID, media, { caption: "🤖 Found by AI" });
                        } else {
                            console.log("No match.");
                        }
                    } catch (e) {
                        console.error("Error parsing Python output:", e);
                        console.error("Raw stdout was:", stdout);
                    } finally {
                        // CLEANUP: Always delete the temp file
                        if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
                    }
                });

            } catch (err) {
                console.error("Error in loop:", err);
            }
        }
    } catch (error) {
        console.error("Error in message handler:", error);
    }
});

client.initialize();
