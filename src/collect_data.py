"""Collect English comments about the Galaxy S25 from r/Android using the Reddit API (PRAW).

Credentials are read from environment variables. Create a Reddit "script" app at
https://www.reddit.com/prefs/apps and set:

    export REDDIT_CLIENT_ID=...
    export REDDIT_CLIENT_SECRET=...
    export REDDIT_USERNAME=...
    export REDDIT_PASSWORD=...
"""
import os
import time

import pandas as pd
import praw

# Reddit API credentials (never hard-code these)
CLIENT_ID = os.environ["REDDIT_CLIENT_ID"]
CLIENT_SECRET = os.environ["REDDIT_CLIENT_SECRET"]
USERNAME = os.environ["REDDIT_USERNAME"]
PASSWORD = os.environ["REDDIT_PASSWORD"]

# User agent helps Reddit identify the script
AGENT = f"SamsungSentimentScraper/1.0 by u/{USERNAME}"

# Configuration for the subreddit and search terms
SUB_REDDIT = 'Android'       
SEARCH_TOPIC = '"Galaxy S25" OR "Samsung S25"' 
FILE_NAME = F"{SUB_REDDIT}_Galaxy_comments_test.csv"

# Scraping configuration
collected_comments = []            
target_samples = 2000              
max_comments_per_post = 25        
max_posts_to_check = 200          

# Create Reddit API client
reddit = praw.Reddit(
    client_id=CLIENT_ID,
    client_secret=CLIENT_SECRET,
    user_agent=AGENT,
    username=USERNAME,
    password=PASSWORD
)

print("Connected to Reddit API")

subreddit_instance = reddit.subreddit(SUB_REDDIT)
post_count = 0

print("Starting fetching the data")
for submission in subreddit_instance.search(SEARCH_TOPIC, sort='relevance', limit=max_posts_to_check):

    try:
        # Load all top-level comments quickly
        submission.comments.replace_more(limit=0)
        comment_count_in_post = 0

        for comment in submission.comments.list():
            # Skip deleted or removed comments
            if hasattr(comment, 'body') and comment.body and comment.body not in ('[deleted]', '[removed]'):
                comment_text = comment.body

                print(f"Collected {len(collected_comments)} comments")


                # Filter out non-English comments based on ASCII ratio
                is_likely_english = True
                char_count = 0
                non_ascii_count = 0
                for char in comment_text[:100]: 
                    char_count += 1
                    if ord(char) > 127 and not char.isspace(): non_ascii_count += 1
                if char_count > 0 and (non_ascii_count / char_count) > 0.20: 
                    is_likely_english = False

                if is_likely_english:
                    collected_comments.append(comment_text)
                    comment_count_in_post += 1

            # Stop collecting more comments for this post
            if comment_count_in_post >= max_comments_per_post: break

            # Stop once we hit the overall comment target
            if len(collected_comments) >= target_samples: break

    except praw.exceptions.APIException as api_error:
        print(f"\n PRAW API Warning for post {submission.id}: {api_error}. Skipping.")
        time.sleep(5)  # Handle API rate limits gracefully
        continue
    
    except Exception as e:
        print(f"\n Unexpected error processing comments for post {submission.id}: {e}")
        continue 

    if len(collected_comments) >= target_samples: break

    time.sleep(1)  # Slight delay between posts to avoid being rate-limited
    post_count += 1

# Save comments to CSV
df = pd.DataFrame(collected_comments, columns=['comment_text'])
df.to_csv(FILE_NAME, index=False, encoding='utf-8')
print(f"Data has been collected and {FILE_NAME} file has been created.")
