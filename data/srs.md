# Software Requirements Specification (SRS)
## System Name: CineTicket — Online Cinema Ticket Booking and Seat Selection Module

### 1. Purpose and Scope
This document specifies the functional requirements for the **CineTicket** web application module covering post-showtime seat selection, age restriction and discount calculation, and booking confirmation.

### 2. Out of Scope
The following features are explicitly **out of scope** and do **not** exist in this system:
- User registration, login (authentication / passwords), and user profile management
- Credit card, debit card, or any online payment gateway integration
- Ticket cancellation, refunds, or showtime rescheduling
- Concession stand (popcorn, beverages, etc.) purchases and loyalty point systems

---

### 3. Functional Requirements

#### REQ-01: Ticket Quantity Limit per Transaction
A user can select a minimum of **1** and a maximum of **6** seats (tickets) in a single booking transaction.
- The user cannot proceed to the next step with **0** seats selected.
- If the user attempts to select a 7th seat after selecting 6 seats, the system displays the warning `"A maximum of 6 tickets can be selected per transaction."` and blocks the 7th seat selection.

#### REQ-02: Seat Availability Status Validation
Each seat on the auditorium seating map has one of four statuses: **Available**, **Booked**, **Reserved** (temporarily held in another user's active session), or **Out of Order**.
- The user can only select seats with the **Available** status.
- Seats with **Booked**, **Reserved**, or **Out of Order** status are displayed as disabled and cannot be selected.

#### REQ-03: Single Isolated Empty Seat Rule
When selecting seats within the same row, the user cannot leave a **single isolated empty seat** between their selected seat(s) and an adjacent **Booked/Reserved** seat or the end of the row.
- For example, if seat A1 is Booked and the user leaves A2 empty to select A3, the system displays the warning `"Your selection leaves a single isolated empty seat in the row."` and prevents proceeding.
- Leaving 0 empty seats (adjacent selection) or 2 or more empty seats is valid.

#### REQ-04: Seat Reservation Timeout
Selected seats are temporarily held in **Reserved** status for the user for a maximum of **10 minutes**.
- If the user confirms the booking within the 10-minute window (up to and including 10 minutes 00 seconds), the booking succeeds.
- If 10 minutes expire before confirmation, the reservation is automatically canceled, a timeout message is shown to the user, and the seats revert to **Available** status.

#### REQ-05: Movie Age Restriction Validation
Each movie has one of four age rating labels: **General Audience**, **7+**, **13+**, or **18+**.
- For age-restricted movies (**7+**, **13+**, or **18+**), the user must enter the ticket holder's age as an integer.
- If the entered age is **strictly below** the movie's age rating (e.g., age 6 for a 7+ movie, age 12 for a 13+ movie, or age 17 for an 18+ movie), the system displays an age restriction warning and blocks the booking.
- If the entered age is **equal to or greater than** the movie's age rating (e.g., age 7 for 7+, age 13 for 13+, or age 18 for 18+), the booking is permitted.
- For **General Audience** movies, no age input is requested.

#### REQ-06: Standard Ticket Pricing and Student Discount
The standard price for a **Standard** category seat is **200 TRY**.
- When the user selects the **Student** ticket type, entering a valid student ID number is mandatory. A valid student ID must satisfy **all** of the following rules:
  1. Consists of **exactly 8 numeric digits** (characters `0–9` only).
  2. The **first 2 digits** represent the student's enrollment year and must fall within the active enrollment window of **`18` to `26` inclusive** (covering 2018 through 2026, e.g., `18123456` or `26987654`).
- If the student ID is valid, a **25% discount** is applied to the Standard seat price, resulting in a ticket price of **150 TRY**.
- If the student ID is left blank, has fewer or more than 8 digits, contains non-numeric characters, or has a 2-digit year prefix outside `18–26` (e.g., `17123456` or `27123456`), no discount is applied and the system displays a validation error.

#### REQ-07: VIP Seat Pricing and Discount Exclusion
The price for a **VIP** category seat is **300 TRY**.
- The **student discount does not apply** to VIP seats.
- Even if the user selects the Student ticket type and provides a valid student ID (per REQ-06) for a VIP seat, no discount is applied and the ticket price remains the full **300 TRY**.

#### REQ-08: Contact Information Validation and Booking Confirmation Code
To confirm a booking, the user must provide:
1. A valid **email address** (e.g., `user@example.com`), and
2. A **10-digit numeric mobile phone number** starting with `5` without a leading `0` (e.g., `5321234567`).
- If both inputs are valid, the booking is confirmed and the system generates and displays a unique **6-character alphanumeric** confirmation code (uppercase letters and digits, e.g., `A7K9P2`) on the summary screen.
- If either the email address or phone number is missing or improperly formatted, confirmation is blocked and a field-specific validation error is shown.
