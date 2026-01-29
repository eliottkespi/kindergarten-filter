#!/bin/bash
echo "Removing session data..."
rm -rf .wwebjs_auth
rm -rf .wwebjs_cache
rm -rf tmp_media/*
echo "Done. Please restart the bot to re-scan the QR code."
