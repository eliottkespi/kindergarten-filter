const { Client, LocalAuth } = require('whatsapp-web.js');
const qrcode = require('qrcode-terminal');

const client = new Client({
    authStrategy: new LocalAuth(),
    puppeteer: {
        headless: true,
        args: ['--no-sandbox']
    }
});

client.on('qr', (qr) => {
    // Generate and scan this code with your phone
    console.log('Scan this QR code with WhatsApp to log in:');
    qrcode.generate(qr, { small: true });
});

client.on('ready', async () => {
    console.log('✅ Client is ready!');

    try {
        // Get search term from command line argument (Optional)
        const searchName = process.argv[2];

        if (searchName) {
            console.debug(`Searching for groups matching "${searchName}"...`);
        } else {
            console.log('No search term provided. Listing the 20 most recent groups...');
        }

        // Filter INSIDE the browser for maximum speed
        const groups = await client.pupPage.evaluate(async (query) => {
            const chats = await window.WWebJS.getChats();
            // debugger; // <-- Execution will pause here if DevTools is open

            const processedGroups = chats
                .filter(chat => chat.isGroup)
                .map(chat => {
                    // Fallback to groupMetadata.subject if chat.name is undefined
                    const name = chat.name || (chat.groupMetadata && chat.groupMetadata.subject) || 'Unknown';
                    return {
                        ...chat,
                        name: name
                    };
                });

            if (query) {
                return processedGroups.filter(chat =>
                    chat.name &&
                    chat.name.toLowerCase().includes(query.toLowerCase())
                );
            } else {
                // Sort by timestamp descending (newest first) and take top 20
                return processedGroups
                    .sort((a, b) => (b.timestamp || 0) - (a.timestamp || 0))
                    .slice(0, 20);
            }
        }, searchName);

        console.debug(`Found ${groups.length} group(s)`);

        console.log("----------------------------------------------------------------");
        console.log("GROUP NAME                     || GROUP ID (Copy this)");
        console.log("----------------------------------------------------------------");

        groups.forEach(group => {
            // Pad name for cleaner table alignment
            const name = group.name.padEnd(30, ' ').substring(0, 30);
            const id = group.id._serialized;
            console.log(`${name} || ${id}`);
        });

        console.log("----------------------------------------------------------------");
        console.log("\n-> Copy the ID of your 'Family Group' and paste it into config/default.js");

    } catch (err) {
        console.error('Error fetching chats:', err);
    }

    // Exit the script
    process.exit(0);
});

client.initialize();
