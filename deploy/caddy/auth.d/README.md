Server-only folder. To require a password, create `basicauth.caddy` here on the server (never commit it):

    basic_auth {
        team <hash from: docker compose exec proxy caddy hash-password>
    }

Then `docker compose restart proxy`. Delete the file to remove the password.
